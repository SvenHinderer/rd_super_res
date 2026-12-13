"""
Locations of the files of this project. This module does not depend on TensorFlow, so that it can
be used by the analysis scripts.
"""

import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG_FILE = "configs/config.gin"
PATHS_FILE = "configs/paths.gin"
DUMMY_CONFIG_FILE = "configs/dummy.gin"

RESULTS_DIR = "results"  # subdirectory of a run with the results of the evaluation
# marker in RESULTS_DIR while an evaluation is running; left behind by an interrupted evaluation
EVAL_RUNNING_FILE = "evaluation_running"
RUN_ARGS_FILE = "run_args.json"


def read_paths():
    """
    Returns the paths that are defined in configs/paths.gin as dict with the keys 'dataset_dir',
    'tfrecord_folder' and 'output_dir'.
    """

    path = os.path.join(REPO_ROOT, PATHS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{PATHS_FILE} does not exist.")
    with open(path, encoding="utf-8") as f:
        paths = dict(re.findall(r"^\s*(\w+)\s*=\s*['\"](.*?)['\"]", f.read(), flags=re.MULTILINE))
    for key in ["dataset_dir", "tfrecord_folder", "output_dir"]:
        if key not in paths:
            raise ValueError(f"'{key}' is not defined in {PATHS_FILE}!")
    return paths


def has_complete_results(run_dir):
    """True if the run was evaluated completely: metrics.json exists and no evaluation was interrupted."""
    results_dir = os.path.join(run_dir, RESULTS_DIR)
    return os.path.exists(os.path.join(results_dir, "metrics.json")) and not os.path.exists(
        os.path.join(results_dir, EVAL_RUNNING_FILE)
    )


def suffix(dummy=False, epochs=None):
    """Suffix of the directories of test runs: '_dummy' (tiny model) and/or '_epochs<N>' (shortened training)."""
    return ("_dummy" if dummy else "") + (f"_epochs{epochs}" if epochs else "")


def output_root(dummy=False, epochs=None):
    """Root directory of the runs. Test runs are stored in separate directories, see `suffix`."""
    return os.path.join(REPO_ROOT, read_paths()["output_dir"]).rstrip("/") + suffix(dummy, epochs)


def paper_dir(dummy=False, epochs=None):
    """Directory for the generated tables and figures."""
    return os.path.join(REPO_ROOT, "paper" + suffix(dummy, epochs))
