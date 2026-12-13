import logging
import math
import os
import time

import gin
import numpy as np
import tensorflow as tf

from evaluation.evaluation import EvalLoop
from losses import LossWrapper
from utils.data_transform import DataTransformer
from utils.history import History, is_finished, write_train_state

logger = logging.getLogger(__name__)

# warning at the end of the training if the last validation loss exceeds the best one by more than this percentage
OVERFITTING_WARNING_PCT = 2.0


def _gpu_memory_info():
    """Current and peak GPU memory of this process in GB, for the log."""
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return f"this process: {info['current'] / 2**30:.1f} GB used, peak {info['peak'] / 2**30:.1f} GB"
    except Exception:  # no GPU
        return "no GPU memory information"


@gin.configurable
class Trainer:
    def __init__(
        self,
        model,
        datasets,
        data_transformer: DataTransformer,
        run_dir,
        epochs,
        learning_rate,
        lr_decay_rate,
        loss_names,
        loss_weights,
        loss_transform_data_back,
        max_global_norm_grads,
        val_metric_names=(),
        accumulation_steps=1,
    ):
        """
        Training of a model with Adam. An interrupted training is continued from the last finished epoch.

        After each epoch, the losses are evaluated in inference mode (no dropout) on the validation set, on a
        fixed subset of the training set and on the test set. The checkpoint with the lowest validation loss is
        kept in <run_dir>/checkpoint_best, the last one in <run_dir>/checkpoint_latest. The test set only gives
        the test curve of the training figures, nothing is selected with it. Each epoch appends a row to
        <run_dir>/history.csv with
            train_loss            training loss, mean over the batches of the epoch in training mode
            train_eval_loss       training loss on the training subset, in inference mode
            val_loss, test_loss   training loss on the validation and the test set, in inference mode
            <set>_<key>           the individual losses and (except for <set> = train) the val_metric_names
            grad_norm             mean global norm of the gradients before clipping
            nonfinite_batches     number of sub-batches with non-finite loss or gradients (left out of the update)

        Args:
            model: the model to train.
            datasets: dict of datasets of (low_res, high_res, info) batches: 'train', 'train_eval', 'val' and
                optionally 'test'.
            data_transformer: DataTransformer of the data pipeline.
            run_dir: directory of the run.
            epochs: total number of epochs.
            learning_rate, lr_decay_rate: the learning rate of epoch e (from 0) is learning_rate * lr_decay_rate^e.
            loss_names, loss_weights, loss_transform_data_back: the training loss, see LossWrapper.
            max_global_norm_grads: clip norm of tf.clip_by_global_norm.
            val_metric_names: additional metrics (losses.py) on linear-scale magnitudes, e.g. the LSD, which
                makes runs with different training losses comparable.
            accumulation_steps: each batch is processed in this number of sub-batches, whose averaged gradients
                give one update (the same update with less GPU memory). Increased automatically if the GPU runs
                out of memory.
        """

        self.model = model
        self.datasets = datasets
        self.data_transformer = data_transformer
        self.run_dir = run_dir
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.lr_decay_rate = lr_decay_rate
        self.max_global_norm_grads = max_global_norm_grads

        self.train_loss_obj = LossWrapper(loss_names, loss_weights, loss_transform_data_back, data_transformer)
        # evaluation: the training loss plus the additional metrics with weight 0
        val_metric_names = [name for name in val_metric_names if name not in self.train_loss_obj.keys]
        val_loss_obj = LossWrapper(
            [*loss_names, *val_metric_names],
            [*loss_weights, *[0.0] * len(val_metric_names)],
            [*loss_transform_data_back, *[True] * len(val_metric_names)],
            data_transformer,
        )
        self.val_loop = EvalLoop(model, data_transformer, val_loss_obj)
        self.train_eval_loop = EvalLoop(model, data_transformer, val_loss_obj)
        self.test_loop = EvalLoop(model, data_transformer, val_loss_obj)

        # metrics of the training steps of an epoch
        self.train_loss = tf.keras.metrics.Mean()
        self.train_loss_parts = [tf.keras.metrics.Mean() for _ in self.train_loss_obj.keys]
        self.global_norm_grads = tf.keras.metrics.Mean()
        self.num_nonfinite_batches = tf.keras.metrics.Sum(dtype=tf.int32)
        self.train_metrics = [
            self.train_loss,
            *self.train_loss_parts,
            self.global_norm_grads,
            self.num_nonfinite_batches,
        ]

        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
        self.accumulated_grads = [
            tf.Variable(tf.zeros_like(v), trainable=False) for v in self.model.trainable_variables
        ]

        self.current_step = tf.Variable(1, trainable=False, name="step")
        self.current_epoch = tf.Variable(0, trainable=False, name="epoch")  # number of completed epochs
        self.ckpt = tf.train.Checkpoint(
            step=self.current_step, epoch=self.current_epoch, optimizer=self.optimizer, net=self.model
        )
        self.ckpt_manager_best = tf.train.CheckpointManager(
            self.ckpt, os.path.join(run_dir, "checkpoint_best"), max_to_keep=1
        )
        self.ckpt_manager_latest = tf.train.CheckpointManager(
            self.ckpt, os.path.join(run_dir, "checkpoint_latest"), max_to_keep=1
        )

        # Continue an interrupted training. The number of sub-batches starts again from the configured value, so
        # that an out-of-memory error of an earlier attempt (e.g. on a shared GPU) does not slow down the rest.
        self.accumulation_steps = accumulation_steps
        self._train_step = self._make_train_step(self.accumulation_steps)
        if self.ckpt_manager_latest.latest_checkpoint:
            logger.info(f"Continuing the training from {self.ckpt_manager_latest.latest_checkpoint}")
            # Create the optimizer variables now, so that they are restored immediately. Otherwise they are
            # restored at the first apply_gradients and overwrite the learning rate that train() sets.
            self.optimizer._create_all_weights(self.model.trainable_variables)
            self.ckpt.restore(self.ckpt_manager_latest.latest_checkpoint).assert_existing_objects_matched()

    def _make_train_step(self, accumulation_steps):
        @tf.function
        def train_step(low_res_cplx, high_res_cplx):
            low_res_comp = self.data_transformer.model_input(low_res_cplx)
            sub_batch_size = low_res_comp.shape[0] // accumulation_steps
            variables = self.model.trainable_variables

            for accumulated in self.accumulated_grads:
                accumulated.assign(tf.zeros_like(accumulated))

            for step in tf.range(accumulation_steps):
                # one sub-batch after another to save memory
                tf.autograph.experimental.set_loop_options(parallel_iterations=1)

                start = step * sub_batch_size
                low_res_comp_step = low_res_comp[start : start + sub_batch_size]
                high_res_cplx_step = high_res_cplx[start : start + sub_batch_size]

                with tf.GradientTape() as tape:
                    super_res_comp_step = self.model(low_res_comp_step, training=True)
                    losses = self.train_loss_obj.per_example_losses(high_res_cplx_step, super_res_comp_step)
                    per_example_loss = self.train_loss_obj.weighted_sum(losses)
                    loss = tf.reduce_mean(per_example_loss)

                gradients = tape.gradient(loss, variables, unconnected_gradients=tf.UnconnectedGradients.ZERO)
                gradients = [tf.convert_to_tensor(g) for g in gradients]

                # sub-batches with non-finite loss or gradients are left out of the accumulated gradient (the
                # optimizer step is still made)
                is_finite = tf.reduce_all([tf.reduce_all(tf.math.is_finite(g)) for g in gradients])
                is_finite = tf.logical_and(is_finite, tf.reduce_all(tf.math.is_finite(per_example_loss)))
                self.num_nonfinite_batches.update_state(tf.cast(tf.logical_not(is_finite), tf.int32))
                if is_finite:
                    self.train_loss.update_state(per_example_loss)
                    for metric, loss_part in zip(self.train_loss_parts, losses):
                        metric.update_state(loss_part)
                    for accumulated, gradient in zip(self.accumulated_grads, gradients):
                        accumulated.assign_add(gradient / accumulation_steps)

            gradients = [tf.convert_to_tensor(accumulated) for accumulated in self.accumulated_grads]
            global_norm = tf.linalg.global_norm(gradients)
            self.global_norm_grads.update_state(global_norm)
            gradients, _ = tf.clip_by_global_norm(gradients, self.max_global_norm_grads, global_norm)
            self.optimizer.apply_gradients(zip(gradients, variables))

        return train_step

    def _train_batch(self, low_res_cplx, high_res_cplx):
        """One training step. If the GPU runs out of memory, the batch is repeated with more sub-batches."""
        batch_size = int(low_res_cplx.shape[0])
        if batch_size % self.accumulation_steps != 0:
            raise ValueError(
                f"Batch size {batch_size} is not divisible by the number of accumulation steps "
                f"{self.accumulation_steps}!"
            )
        # state of the metrics before the batch, restored if the batch is repeated
        snapshot = [[variable.numpy() for variable in metric.variables] for metric in self.train_metrics]
        while True:
            try:
                self._train_step(low_res_cplx, high_res_cplx)
                return
            except tf.errors.ResourceExhaustedError as error:
                # the next larger divisor of the batch size
                divisors = [n for n in range(self.accumulation_steps + 1, batch_size + 1) if batch_size % n == 0]
                if not divisors:
                    raise
                self.accumulation_steps = divisors[0]
                self._train_step = self._make_train_step(self.accumulation_steps)
                for metric, values in zip(self.train_metrics, snapshot):
                    for variable, value in zip(metric.variables, values):
                        variable.assign(value)
                logger.info(
                    f"Out of GPU memory during training ({_gpu_memory_info()}): {str(error).splitlines()[0][:200]}"
                )
                logger.info(
                    f"Splitting each batch into {self.accumulation_steps} sub-batches of "
                    f"{batch_size // self.accumulation_steps} examples"
                )

    def _learning_rate(self, epoch):
        return self.learning_rate * self.lr_decay_rate**epoch

    def _evaluate(self):
        """Losses in inference mode on the validation set, the training subset and (if given) the test set."""
        val = self.val_loop.run(self.datasets["val"])
        train_eval = self.train_eval_loop.run(self.datasets["train_eval"])
        row = {
            "train_eval_loss": float(np.mean(train_eval.total_loss)),
            "val_loss": float(np.mean(val.total_loss)),
            **{f"val_{key}": value for key, value in val.mean_losses().items()},
            **{f"train_eval_{key}": value for key, value in train_eval.mean_losses().items()},
        }
        if "test" in self.datasets:
            test = self.test_loop.run(self.datasets["test"])
            row["test_loss"] = float(np.mean(test.total_loss))
            row.update({f"test_{key}": value for key, value in test.mean_losses().items()})
        return row

    def _state(self, history, finished):
        best_epoch, best_loss = history.best()
        return {
            "finished": finished,
            "epochs_trained": int(self.current_epoch.numpy()),
            "epochs": self.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_loss if math.isfinite(best_loss) else None,
            "accumulation_steps": self.accumulation_steps,
        }

    def _finish_epoch(self, history, row):
        """Save the best checkpoint if the validation loss improved and append the row to the history."""
        _, best_loss = history.best()
        is_best = row["val_loss"] < best_loss or len(history) == 0
        if is_best:
            save_path = self.ckpt_manager_best.save()
            logger.info(f"Saved best checkpoint of epoch {row['epoch']}: {save_path}")
        row["is_best"] = int(is_best)
        history.append(row)

    def train(self):
        """Train the model. Returns the summary of the training, see History.summary."""

        start_epoch = int(self.current_epoch.numpy())
        history = History(self.run_dir)
        history.truncate(start_epoch)

        if is_finished(self.run_dir):
            logger.info("The training of this run is already finished.")
            return history.summary()

        logger.info("------------------------Start the training process------------------------")
        if start_epoch > 0 and not history.has_epoch(start_epoch):
            # interrupted after the checkpoint of the epoch was saved, but before its evaluation
            self._finish_epoch(history, {"epoch": start_epoch, **self._evaluate()})

        for epoch in range(start_epoch, self.epochs):
            start_time = time.time()
            learning_rate = self._learning_rate(epoch)
            self.optimizer.learning_rate = learning_rate
            for metric in self.train_metrics:
                metric.reset_states()

            for batch_idx, (low_res_cplx, high_res_cplx, _) in enumerate(self.datasets["train"]):
                self._train_batch(low_res_cplx, high_res_cplx)
                self.current_step.assign_add(1)

                if epoch == start_epoch and batch_idx == 1:
                    for i in range(len(tf.config.list_physical_devices("GPU"))):
                        mem_info = tf.config.experimental.get_memory_info(f"GPU:{i}")
                        logger.info(f"Memory info training, GPU:{i}: {mem_info}")

            self.current_epoch.assign_add(1)
            self.ckpt_manager_latest.save()
            time_train = time.time() - start_time

            row = {
                "epoch": epoch + 1,
                "learning_rate": learning_rate,
                "train_loss": float(self.train_loss.result().numpy()),
                **{
                    f"train_{key}": float(metric.result().numpy())
                    for key, metric in zip(self.train_loss_obj.keys, self.train_loss_parts)
                },
                "grad_norm": float(self.global_norm_grads.result().numpy()),
                "nonfinite_batches": int(self.num_nonfinite_batches.result().numpy()),
                **self._evaluate(),
                "time_train_s": round(time_train, 1),
            }
            row["time_s"] = round(time.time() - start_time, 1)
            self._finish_epoch(history, row)

            best_epoch, best_loss = history.best()
            logger.info(
                f"epoch {epoch + 1}/{self.epochs}: train_loss {row['train_loss']:.5f}, "
                f"train_eval_loss {row['train_eval_loss']:.5f}, val_loss {row['val_loss']:.5f} "
                f"(best: {best_loss:.5f} in epoch {best_epoch}), {row['time_s']:.0f} s"
            )
            write_train_state(self.run_dir, self._state(history, finished=False))

        write_train_state(self.run_dir, self._state(history, finished=True))

        summary = history.summary()
        logger.info(f"Summary of the training: {summary}")
        if summary and summary["val_increase_pct"] > OVERFITTING_WARNING_PCT:
            logger.warning(
                f"The validation loss increased by {summary['val_increase_pct']:.1f} % after epoch "
                f"{summary['best_epoch']} (possible overfitting). The checkpoint of the best epoch is in "
                f"checkpoint_best, which is evaluated by default (experiment.ckpt_type)."
            )
        logger.info("------------------------End of the training process------------------------")
        return summary
