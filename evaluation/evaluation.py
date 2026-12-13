import csv
import dataclasses
import json
import logging
import os
import time

import gin
import numpy as np
import tensorflow as tf

from evaluation.cost import count_flops, measure_inference
from evaluation.detection import DetectionEvaluator
from losses import LossWrapper
from utils import project
from utils.data_transform import DataTransformer

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class EvalResult:
    """
    Result of EvalLoop.run.

    Attributes:
        losses: dict, key of the loss -> array with the value of each example
        total_loss: array with the weighted sum of the losses of each example
        index: array with the position of each example in its TFRecord file
        location: array with the index of the recording location of each example
        examples: None or dict with the maps of the requested examples, see EvalLoop.run
    """

    losses: dict
    total_loss: np.ndarray
    index: np.ndarray
    location: np.ndarray
    examples: dict

    def mean_losses(self):
        return {key: float(np.mean(values)) for key, values in self.losses.items()}


class EvalLoop:
    """Runs a model on a dataset in inference mode and computes the losses of a LossWrapper for every example."""

    def __init__(self, model, data_transformer: DataTransformer, loss_obj: LossWrapper):
        self.model = model
        self.data_transformer = data_transformer
        self.loss_obj = loss_obj
        self._sub_batch_size = None  # None: process each batch at once

    @tf.function(reduce_retracing=True)
    def _forward(self, low_res_comp):
        return self.model(low_res_comp, training=False)

    def model_input(self, low_res_cplx):
        """
        Input of the model: the transformed low-resolution maps (DataTransformer.model_input), or the complex
        maps for the l1 extrapolation (models/classical.py), which needs the phase.
        """
        if getattr(self.model, "complex_input", False):
            return low_res_cplx
        return self.data_transformer.model_input(low_res_cplx)

    def predict(self, low_res_cplx):
        """
        Output of the model for a batch of complex low-resolution maps. If the batch does not fit
        into the memory of the GPU, it is processed in smaller and smaller parts.
        """

        low_res_comp = self.model_input(low_res_cplx)
        while True:
            try:
                if self._sub_batch_size is None:
                    return self._forward(low_res_comp)
                parts = [
                    self._forward(low_res_comp[start : start + self._sub_batch_size])
                    for start in range(0, low_res_comp.shape[0], self._sub_batch_size)
                ]
                return tf.concat(parts, axis=0)
            except tf.errors.ResourceExhaustedError:
                current = self._sub_batch_size or int(low_res_comp.shape[0])
                if current == 1:
                    raise
                self._sub_batch_size = max(1, current // 2)
                logger.info(f"Out of GPU memory during inference, using sub-batches of {self._sub_batch_size}")

    @tf.function(reduce_retracing=True)
    def _losses(self, high_res_cplx, super_res_comp):
        losses = self.loss_obj.per_example_losses(high_res_cplx, super_res_comp)
        return tf.stack(losses), self.loss_obj.weighted_sum(losses)

    def run(self, dataset, example_positions=(), detection: DetectionEvaluator = None):
        """
        Evaluate the whole dataset.

        Args:
            dataset: dataset of (low_res, high_res, info) batches
            example_positions: positions (in the order of the dataset) of examples whose maps are returned
            detection: optional DetectionEvaluator that is updated with all maps

        Returns:
            EvalResult. If example_positions is not empty, its attribute `examples` is a dict with
                'index':     position of the examples in the TFRecord file
                'low_res':   linear-scale magnitudes of the most recent low-resolution frame
                'super_res': linear-scale magnitudes of the super-resolved map
                'high_res':  linear-scale magnitudes of the high-resolution map
        """

        example_positions = set(int(p) for p in example_positions)
        losses, total_loss, index, location = [], [], [], []
        examples = {"index": [], "low_res": [], "super_res": [], "high_res": []}
        transformer = self.data_transformer

        position = 0
        for low_res_cplx, high_res_cplx, info in dataset:
            super_res_comp = self.predict(low_res_cplx)
            batch_losses, batch_total_loss = self._losses(high_res_cplx, super_res_comp)
            losses.append(batch_losses.numpy())
            total_loss.append(batch_total_loss.numpy())
            index.append(info["index"].numpy())
            location.append(info["location"].numpy())

            batch_size = int(low_res_cplx.shape[0])
            selected = [i for i in range(batch_size) if position + i in example_positions]
            if detection is not None or selected:
                # linear-scale magnitudes (batch, range, Doppler, 1)
                high_res = tf.abs(high_res_cplx)
                super_res = transformer.backward(super_res_comp)
                if detection is not None:
                    detection.update(high_res, super_res)
                for i in selected:
                    examples["index"].append(int(info["index"][i]))
                    examples["low_res"].append(np.abs(low_res_cplx[i, :, :, -1].numpy()))
                    examples["super_res"].append(super_res[i, :, :, 0].numpy())
                    examples["high_res"].append(high_res[i, :, :, 0].numpy())
            position += batch_size

        losses = np.concatenate(losses, axis=1)
        return EvalResult(
            losses={key: losses[i] for i, key in enumerate(self.loss_obj.keys)},
            total_loss=np.concatenate(total_loss),
            index=np.concatenate(index),
            location=np.concatenate(location),
            examples={key: np.stack(value) for key, value in examples.items()} if example_positions else None,
        )


def restore_model_weights(model, ckpt_dir):
    """
    Restore the weights of `model` from the latest checkpoint in `ckpt_dir`. Raises an error if the
    weights in the checkpoint do not match the model.

    Returns:
        path of the checkpoint and the number of epochs the model was trained
    """

    ckpt_path = tf.train.latest_checkpoint(ckpt_dir)
    if not ckpt_path:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")

    # tf.train.Checkpoint silently ignores weights that exist only in the model or only in the checkpoint.
    suffix = "/.ATTRIBUTES/VARIABLE_VALUE"
    names_ckpt = [
        name
        for name, _ in tf.train.list_variables(ckpt_path)
        if name.startswith("net/") and name.endswith(suffix) and ".OPTIMIZER_SLOT" not in name
    ]
    if len(names_ckpt) != len(model.weights):
        raise ValueError(
            f"The checkpoint {ckpt_path} contains {len(names_ckpt)} weight tensors of the model, but the model "
            f"that was built from the configuration has {len(model.weights)}. The checkpoint was probably "
            f"trained with a different model configuration or a different version of the code."
        )

    logger.info(f"Loading checkpoint {ckpt_path}")
    epoch = tf.Variable(0, trainable=False, name="epoch")
    tf.train.Checkpoint(epoch=epoch, net=model).restore(ckpt_path).expect_partial()
    return ckpt_path, int(epoch.numpy())


@gin.configurable
class Evaluator:
    def __init__(
        self,
        model,
        ds_test,
        data_transformer: DataTransformer,
        dataset_info,
        results_dir,
        metric_names,
        num_examples=24,
        evaluate_detection=True,
        measure_cost=True,
        num_cost_examples=100,
    ):
        """
        Evaluation of a model on the test set. The following files are written to `results_dir`:

            metrics.json       mean of all metrics over the test set
            per_example.csv    all metrics for each example of the test set
            detection.json     detection-oriented evaluation, see evaluation/detection.py
            cost.json          parameters, floating-point operations, inference time and memory
            examples.npz       low-resolution, super-resolved and high-resolution maps of some examples

        Args:
            model: the model with the weights to evaluate
            ds_test: test dataset of (low_res, high_res, info) batches
            data_transformer: DataTransformer of the data pipeline
            dataset_info: metadata of the dataset as returned by DatasetLoader.load_datasets
            results_dir: directory for the results
            metric_names: names of the metrics, see losses.py. All metrics are computed on
                linear-scale magnitudes.
            num_examples: number of examples whose maps are saved. They are evenly spread over the test set.
            evaluate_detection: whether to run the detection-oriented evaluation
            measure_cost: whether to measure the computational cost
            num_cost_examples: number of test examples on which the inference time is measured, evenly spread
                over the test set (the time does not depend on the content of an example)
        """

        self.model = model
        self.ds_test = ds_test
        self.data_transformer = data_transformer
        self.dataset_info = dataset_info
        self.results_dir = results_dir
        self.num_examples = num_examples
        self.evaluate_detection = evaluate_detection
        self.measure_cost = measure_cost
        self.num_cost_examples = num_cost_examples

        num_metrics = len(metric_names)
        self.loss_obj = LossWrapper(metric_names, [0.0] * num_metrics, [True] * num_metrics, data_transformer)

    def evaluate(self, metadata=None):
        """
        Args:
            metadata: dict with additional information that is saved in metrics.json, e.g. the checkpoint
        """

        os.makedirs(self.results_dir, exist_ok=True)
        # marker of an evaluation in progress, removed at the end: an interrupted evaluation (e.g. time limit
        # during the detection or cost measurement) is recognized and repeated, see project.has_complete_results
        running_marker = os.path.join(self.results_dir, project.EVAL_RUNNING_FILE)
        with open(running_marker, mode="w", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        t_start = time.time()
        logger.info("------------------------Starting evaluation on the test set------------------------")

        shapes = self.data_transformer.get_data_shapes()
        num_test_examples = self.dataset_info["num_examples"]["test"]
        positions = np.unique(
            np.linspace(0, num_test_examples - 1, min(self.num_examples, num_test_examples)).astype(int)
        )
        detection = DetectionEvaluator(shape_map=shapes["high_res"][:2]) if self.evaluate_detection else None

        loop = EvalLoop(self.model, self.data_transformer, self.loss_obj)
        result = loop.run(self.ds_test, positions, detection)

        metrics = result.mean_losses()
        for key, value in metrics.items():
            logger.info(f"Test {key}: {value}")
        self._write_json(
            "metrics.json", {"num_examples": int(len(result.index)), "metrics": metrics, **(metadata or {})}
        )

        # a location that is not in the metadata (DatasetLoader: -1 if a record has none) is written as index
        locations, environments = self.dataset_info.get("locations"), self.dataset_info.get("environments")
        with open(os.path.join(self.results_dir, "per_example.csv"), mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "location", "environment", *result.losses.keys()])
            for i in range(len(result.index)):
                idx_location = int(result.location[i])
                known = locations is not None and 0 <= idx_location < len(locations)
                writer.writerow(
                    [
                        int(result.index[i]),
                        locations[idx_location] if known else idx_location,
                        environments[idx_location] if known and environments else "",
                        *[repr(float(values[i])) for values in result.losses.values()],
                    ]
                )

        if result.examples is not None:
            np.savez_compressed(os.path.join(self.results_dir, "examples.npz"), **result.examples)

        if detection is not None:
            self._write_json("detection.json", detection.result())

        if self.measure_cost:
            if hasattr(self.model, "flops_per_example"):  # counted analytically (FFTs)
                flops = self.model.flops_per_example()
            else:
                flops = count_flops(self.model, shapes["low_res"])
            cost = {
                "parameters": int(self.model.count_params()),
                "flops": flops,
                "input_shape": list(shapes["low_res"]),
            }
            # single examples as NumPy arrays, so that the inputs do not occupy GPU memory during the measurement
            inputs = [
                loop.model_input(low_res_cplx[i : i + 1]).numpy()
                for low_res_cplx, _, _ in self.ds_test
                for i in range(int(low_res_cplx.shape[0]))
            ]
            positions = np.linspace(0, len(inputs) - 1, min(self.num_cost_examples, len(inputs))).astype(int)
            cost.update(measure_inference(self.model, [inputs[p] for p in np.unique(positions)]))
            logger.info(f"Computational cost: {cost}")
            self._write_json("cost.json", cost)

        os.remove(running_marker)
        logger.info(
            f"------------------------End of evaluation ({time.time() - t_start:.0f} s)------------------------"
        )
        return metrics

    def _write_json(self, name, data):
        with open(os.path.join(self.results_dir, name), mode="w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
