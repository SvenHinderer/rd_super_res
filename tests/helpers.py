"""
Common setup of the tests: TensorFlow on the CPU (the GPU stays free for runs), the gin configuration of the
repository, and the dataset metadata, built from constants (no data files are read).

Run all tests from the repository root with

    python -m unittest discover -s tests -t . -v

or a single test file directly, from any directory or in Spyder, e.g. python tests/test_baselines.py
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# imported after the settings above, which must be made before TensorFlow is imported
import gin
import numpy as np
import tensorflow as tf

import main  # for its effect only: registers the gin-configurable classes and functions
from utils import project
from utils.data_transform import DataTransformer
from utils.range_doppler import rD_processing

NUM_SAMPLES, NUM_CHIRPS = 512, 64


def setup(factor=2, zero_padding=True):
    """Parse the configuration and return (data_transformer, dataset_info) as DatasetLoader would for `factor`."""
    gin.clear_config()
    # the includes of config.gin (configs/paths.gin, configs/eval.gin) are relative to the repository root, so
    # it is parsed there; the working directory is restored (the tests can be run from any directory)
    working_dir = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        gin.parse_config_file(project.CONFIG_FILE, skip_unknown=True)
        gin.parse_config(f"sampling_rate = {factor}")
    finally:
        os.chdir(working_dir)
    discarded_samples = (NUM_SAMPLES - NUM_SAMPLES // factor) // 2
    discarded_chirps = (NUM_CHIRPS - NUM_CHIRPS // factor) // 2
    info = {
        "num_samples": NUM_SAMPLES,
        "num_chirps": NUM_CHIRPS,
        "factor_downsampling": factor,
        "discarded_samples": [discarded_samples] * 2,
        "discarded_chirps": [discarded_chirps] * 2,
        "num_frames": 1,
        "paddings_low_res": (
            {"samples": [discarded_samples] * 2, "chirps": [discarded_chirps] * 2} if zero_padding else None
        ),
    }
    return DataTransformer(meta_data_ds=info), info


def crop(frames, info):
    """center samples and chirps of high-res. frames (B, chirps, samples), as kept for the low-res. frames"""
    (c0, c1), (s0, s1) = info["discarded_chirps"], info["discarded_samples"]
    return frames[:, c0 : frames.shape[1] - c1, s0 : frames.shape[2] - s1]


def remove_mean(frames):
    """mean of each chirp removed, as by DatasetCreator._preprocess"""
    return frames - frames.mean(axis=-1, keepdims=True)


def low_res_frames(frames, info):
    """low-res. frames as stored: high-res. frames truncated, then each chirp minus its mean over the kept samples"""
    return remove_mean(crop(frames, info))


def low_res_maps(frames, info):
    """
    complex low-res. maps (B, range bins, Doppler bins, 1) of high-res. frames as in the data pipeline:
    zero-padded to the high-res. grid if info["paddings_low_res"] is set, else with the bins of the low-res. frame
    """
    lr = tf.constant(low_res_frames(frames, info), tf.float32)
    lr = rD_processing(lr, whether_fftshift=True, zero_paddings=info["paddings_low_res"])
    return lr.numpy().transpose(2, 0, 1)[..., None]


def high_res_maps(frames):
    """complex high-res. maps (B, range bins, Doppler bins, 1) as in the data pipeline (mean of each chirp removed)"""
    hr = rD_processing(tf.constant(remove_mean(frames), tf.float32), whether_fftshift=True)
    return hr.numpy().transpose(2, 0, 1)[..., None]


def targets(amplitudes, doppler_bins, range_bins, phases=None):
    """
    real high-res. frame (chirps, samples) of targets at (possibly fractional) high-res. bins. range_bins are
    frequency indices of the range FFT: the target appears in map row range_bin - FIRST_RANGE_BIN (the DC bin
    is dropped); doppler_bins are relative to zero velocity.
    """
    m, n = np.arange(NUM_CHIRPS)[:, None], np.arange(NUM_SAMPLES)[None]
    phases = np.zeros(len(amplitudes)) if phases is None else phases
    x = np.zeros((NUM_CHIRPS, NUM_SAMPLES))
    for a, d, r, p in zip(amplitudes, doppler_bins, range_bins, phases):
        x += a * np.cos(2 * np.pi * (d * m / NUM_CHIRPS + r * n / NUM_SAMPLES) + p)
    return x
