"""
Entry point for training and evaluation, see README.md.

    python main.py --run_name r0_s1                 # train and evaluate (in a new process) a run of experiments.py
    python main.py --run_name r0_s1 --eval_only     # evaluate a trained run again
    python main.py --run_name r0_s1 --resolution    # only the resolution test with injected targets
    python main.py --run_name test --gin_bind "Trainer.epochs = 5"     # run with own settings
    python main.py --create_tfrecords               # create the TFRecord files from the raw dataset

All runs are usually started with scripts/run.sh.
"""

import argparse
import json
import logging
import os
import sys
import time

# Keras 2 instead of Keras 3; must be set before TensorFlow is imported
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import gin
import numpy as np
import tensorflow as tf

import experiments
from evaluation.evaluation import EvalLoop, Evaluator, restore_model_weights
from evaluation.resolution import ResolutionEvaluator
from models.models import NON_LEARNED_MODELS, choose_model
from train import Trainer
from utils import project
from utils.datasets_creator import DatasetCreator
from utils.datasets_loader import DatasetLoader
from utils.history import is_finished

logger = logging.getLogger(__name__)


def configure_gpus():
    """
    Allocate GPU memory on demand instead of reserving the whole GPU, so that the peak memory of the process is
    measurable and other processes on a shared GPU do not run out of memory.
    """
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)


def log_gpus():
    for i, gpu in enumerate(tf.config.list_physical_devices("GPU")):
        details = tf.config.experimental.get_device_details(gpu)
        logger.info(f"GPU {i}: {details.get('device_name', '?')}")
    logger.info(f"CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Range-Doppler super-resolution: training and evaluation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--run_name",
        type=str,
        help="Name of the run and of its directory. If it is a run of experiments.py, its settings are used.",
    )
    parser.add_argument(
        "--gin_bind",
        type=str,
        action="append",
        default=[],
        help='Gin binding to override the configuration, e.g. "Trainer.epochs = 10". Can be given several times.',
    )
    parser.add_argument(
        "--eval_only", action="store_true", help="Evaluate an existing run again (with its saved settings)."
    )
    parser.add_argument(
        "--resolution",
        action="store_true",
        help="Only the resolution test with injected point targets (evaluation/resolution.py) of an existing "
        "run, written to results/resolution.json. The other results are not changed.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help=f"Quick test with the settings of {project.DUMMY_CONFIG_FILE} (tiny model, few examples, two epochs). "
        f"The run is stored in <output_dir>_dummy.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Shorter training with this number of epochs (full model and data), to test the evaluation. "
        "The run is stored in <output_dir>_epochs<N>.",
    )
    parser.add_argument(
        "--create_tfrecords", action="store_true", help="Create the TFRecord files from the raw dataset and exit."
    )
    args = parser.parse_args()
    if args.resolution:
        args.eval_only = True  # with the saved settings of the trained run
    if not args.create_tfrecords and not args.run_name:
        parser.error("--run_name is required.")
    return args


def resolve_binds(args, run_dir):
    """
    Gin bindings of the run: those of experiments.py (if the run is defined there), then those of the command
    line. They are saved in <run_dir>/run_args.json. For an existing run, the saved bindings are used for the
    evaluation and must be identical for the training.
    """

    path = os.path.join(run_dir, project.RUN_ARGS_FILE)
    saved = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)["gin_bind"]

    registered = experiments.RUNS.get(args.run_name)
    epochs_bind = [f"Trainer.epochs = {args.epochs}"] if args.epochs else []

    if args.eval_only:
        if saved is None:
            sys.exit(f"The run '{args.run_name}' does not exist in {os.path.dirname(run_dir)}, train it first.")
        if registered is not None and registered != saved[: len(registered)]:
            logger.warning(
                f"The settings of '{args.run_name}' in experiments.py differ from the settings the run was "
                f"trained with. The saved settings are used: {saved}"
            )
        return [*saved, *args.gin_bind, *epochs_bind]

    binds = [*(registered or []), *args.gin_bind, *epochs_bind]
    if saved is not None and saved != binds:
        sys.exit(
            f"The run '{args.run_name}' exists already with different settings.\n  saved:     {saved}\n"
            f"  requested: {binds}\nDelete {run_dir} to train it again, or use another --run_name."
        )
    os.makedirs(run_dir, exist_ok=True)
    with open(path, mode="w", encoding="utf-8") as f:
        json.dump({"gin_bind": binds}, f, indent=4)
    return binds


def parse_configuration(args, binds):
    """configs/config.gin, then configs/dummy.gin (with --dummy), then the bindings of the run."""
    gin.clear_config()
    gin.parse_config_file(project.CONFIG_FILE)
    if args.dummy:
        gin.parse_config_file(project.DUMMY_CONFIG_FILE)
    gin.parse_config(binds)


@gin.configurable
def experiment(
    run_name,
    run_dir,
    model_name,
    eval_only=False,
    resolution_only=False,
    seed=None,
    ckpt_type="checkpoint_best",
    stop_after_training=False,
):
    """
    Train (if not finished yet) and evaluate a model.

    Args:
        run_name: name of the run.
        run_dir: directory of the run.
        model_name: name of the model, see models.models.choose_model.
        eval_only: only evaluate the run.
        resolution_only: only the resolution test with injected targets (results/resolution.json).
        seed: random seed for the initialization of the weights, dropout and shuffling. None: no fixed seed.
        ckpt_type: checkpoint that is evaluated: 'checkpoint_best' (lowest validation loss, i.e. early stopping
            on the validation set) or 'checkpoint_latest' (after the last epoch).
        stop_after_training: return after a training in this process, without evaluating (see
            evaluate_in_new_process).

    Returns:
        True if it stopped after a training because of stop_after_training.
    """

    results_dir = os.path.join(run_dir, project.RESULTS_DIR)
    learned = model_name not in NON_LEARNED_MODELS  # models without weights are only evaluated
    finished = is_finished(run_dir) or not learned
    if not eval_only and finished and project.has_complete_results(run_dir):
        logger.info(f"The run '{run_name}' is already trained and evaluated. Use --eval_only to evaluate it again.")
        return
    if eval_only and not finished:
        test = "resolution test" if resolution_only else "evaluation"
        sys.exit(f"The training of '{run_name}' is not finished, the {test} is skipped.")
    if ckpt_type not in ("checkpoint_best", "checkpoint_latest"):
        sys.exit(f"Unknown ckpt_type '{ckpt_type}': 'checkpoint_best' or 'checkpoint_latest'.")

    if seed is not None:
        tf.keras.utils.set_random_seed(seed)

    logger.info(f"Run '{run_name}' in {run_dir}")
    log_gpus()
    if not resolution_only:
        with open(os.path.join(run_dir, "config.gin"), "w", encoding="utf-8") as f:
            f.write(gin.config_str())

    datasets, data_transformer, dataset_info = DatasetLoader().load_datasets()

    shapes = data_transformer.get_data_shapes()
    model = choose_model(model_name, shapes, data_transformer, dataset_info)
    model(tf.zeros((1, *shapes["low_res"])))  # create the weights
    model.summary(print_fn=logger.info)
    has_weights = bool(model.trainable_variables)

    if has_weights and not eval_only and not is_finished(run_dir):
        Trainer(model, datasets, data_transformer, run_dir).train()
        if stop_after_training:
            write_operative_config(run_dir, "operative_config.gin")
            return True

    metadata = {"run_name": run_name, "model": model.name}
    if has_weights:
        ckpt_dir = os.path.join(run_dir, ckpt_type)
        ckpt_path, epoch = restore_model_weights(model, ckpt_dir)
        metadata.update({"checkpoint": ckpt_path, "checkpoint_type": ckpt_type, "epoch": epoch})

    if resolution_only:
        resolution_test(model, datasets["test"], data_transformer, dataset_info, results_dir, metadata)
        return

    Evaluator(model, datasets["test"], data_transformer, dataset_info, results_dir).evaluate(metadata)
    write_operative_config(run_dir, "operative_config_eval.gin")
    return False


def write_operative_config(run_dir, file_name):
    """all parameters that were actually used in this process"""
    with open(os.path.join(run_dir, file_name), "w", encoding="utf-8") as f:
        f.write(gin.operative_config_str())


def evaluate_in_new_process(args):
    """
    Replace this process by 'main.py --eval_only' for the same run. The new process starts with an empty GPU:
    the training leaves memory allocated on the GPU (about 3x the weights, e.g. the optimizer state) that
    gc.collect() does not release and that would be counted in the peak memory of cost.json.
    """

    argv = [sys.executable, os.path.abspath(__file__), "--run_name", args.run_name, "--eval_only"]
    if args.dummy:
        argv.append("--dummy")
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    logger.info("Training finished, the evaluation runs in a new process.")
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, argv)


def resolution_test(model, ds_test, data_transformer, dataset_info, results_dir, metadata):
    """Resolution test with injected point targets, see evaluation/resolution.py."""

    t_start = time.time()
    num_examples = sum(int(low_res.shape[0]) for low_res, _, _ in ds_test)
    eval_loop = EvalLoop(model, data_transformer, loss_obj=None)
    result = ResolutionEvaluator(dataset_info).evaluate(eval_loop, ds_test, num_examples)
    if result is None:
        return
    os.makedirs(results_dir, exist_ok=True)
    examples = result.pop("examples")
    with open(os.path.join(results_dir, "resolution.json"), mode="w", encoding="utf-8") as f:
        json.dump({**metadata, **result}, f, indent=4)
    if examples is not None:  # maps around the injected targets, for the figures
        np.savez_compressed(os.path.join(results_dir, "resolution_examples.npz"), **examples)
    logger.info(f"Resolution test: {time.time() - t_start:.0f} s, written to {results_dir}/resolution.json")


if __name__ == "__main__":
    os.chdir(project.REPO_ROOT)
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    logging.getLogger("absl").setLevel(logging.WARNING)  # no status messages of TensorFlow
    logging.getLogger("tensorflow").setLevel(logging.WARNING)
    configure_gpus()

    if args.create_tfrecords:
        gin.parse_config_file(project.CONFIG_FILE)
        gin.parse_config(args.gin_bind)
        DatasetCreator().creating_action()
        sys.exit(0)

    run_dir = os.path.join(project.output_root(args.dummy, args.epochs), args.run_name)
    binds = resolve_binds(args, run_dir)  # creates run_dir for a new run

    file_handler = logging.FileHandler(os.path.join(run_dir, "log.txt"), encoding="utf-8", mode="a")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    logging.getLogger().addHandler(file_handler)

    parse_configuration(args, binds)
    trained = experiment(
        run_name=args.run_name,
        run_dir=run_dir,
        eval_only=args.eval_only,
        resolution_only=args.resolution,
        stop_after_training=True,
    )
    if trained:
        evaluate_in_new_process(args)
