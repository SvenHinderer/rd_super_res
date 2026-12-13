"""
Example for the range-Doppler dataset: load a recording, compute the high-resolution and the
low-resolution range-Doppler map of a frame and plot them. Only NumPy and Matplotlib are needed.

    python example.py [path of a recording (.npy)]

A recording is a float32 array of shape (8, 64, 512): 8 frames, 64 chirps per frame and 512
fast-time samples per chirp of the real-valued baseband signal of one receive antenna.
"""

import glob
import os
import sys

import numpy as np

# radar parameters, see metadata/config.txt of each location
START_FREQUENCY_HZ = 59e9
END_FREQUENCY_HZ = 63e9
CHIRP_REPETITION_TIME_S = 220e-6
NUM_CHIRPS = 64
NUM_SAMPLES = 512
SPEED_OF_LIGHT = 299792458.0  # m/s

RANGE_RESOLUTION_M = SPEED_OF_LIGHT / (2 * (END_FREQUENCY_HZ - START_FREQUENCY_HZ))  # 3.747 cm
VELOCITY_RESOLUTION_MPS = (
    SPEED_OF_LIGHT / (START_FREQUENCY_HZ + END_FREQUENCY_HZ) / (CHIRP_REPETITION_TIME_S * NUM_CHIRPS)
)  # 0.1745 m/s


def hamming_window(length):
    """Periodic Hamming window (as tf.signal.hamming_window)."""
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(length) / length)


def remove_bias(frame):
    """Remove the mean of each chirp."""
    return frame - frame.mean(axis=-1, keepdims=True)


def low_resolution(frame, factor=2):
    """
    Low-resolution frame: the center 1 / factor of the fast-time samples (reduced bandwidth, i.e.
    reduced range resolution) of the center 1 / factor of the chirps (reduced coherent processing
    interval, i.e. reduced velocity resolution) of the raw frame. The sampling rate and the chirp
    repetition time, and with them the maximum range and velocity, are unchanged. The mean of each
    chirp is not removed here: apply remove_bias to the result (mean of the kept samples).
    """
    num_chirps, num_samples = frame.shape
    keep_chirps, keep_samples = num_chirps // factor, num_samples // factor
    start_chirps, start_samples = (num_chirps - keep_chirps) // 2, (num_samples - keep_samples) // 2
    return frame[start_chirps : start_chirps + keep_chirps, start_samples : start_samples + keep_samples]


def range_doppler_map(frame, zero_pad_to=None):
    """
    Complex range-Doppler map of a frame (chirps, samples) without bias.

    The fast-time samples and the chirps are weighted with Hamming windows. If zero_pad_to =
    (chirps, samples) is given, the windowed signal is zero-padded to this size before the FFTs
    (symmetrically, as the samples that were removed for the low-resolution frame). The range bin at
    zero frequency (DC) is dropped, so that the first row is range bin 1, and the Doppler axis is
    shifted, so that zero velocity is in the center.

    Returns an array of shape (range bins, Doppler bins) = (samples / 2, chirps).
    """
    num_chirps, num_samples = frame.shape
    pad_chirps, pad_samples = (0, 0), (0, 0)
    if zero_pad_to is not None:
        missing_chirps, missing_samples = zero_pad_to[0] - num_chirps, zero_pad_to[1] - num_samples
        pad_chirps = (missing_chirps // 2, missing_chirps - missing_chirps // 2)
        pad_samples = (missing_samples // 2, missing_samples - missing_samples // 2)

    # range FFT of the real-valued signal: only non-negative frequencies
    windowed = np.pad(frame * hamming_window(num_samples), ((0, 0), pad_samples))
    range_profiles = np.fft.rfft(windowed, axis=-1)  # (chirps, samples / 2 + 1)

    # Doppler FFT
    windowed = np.pad(range_profiles * hamming_window(num_chirps)[:, np.newaxis], (pad_chirps, (0, 0)))
    rd_map = np.fft.fftshift(np.fft.fft(windowed, axis=0), axes=0)

    return rd_map[:, 1:].T  # (range bins 1 ... samples / 2, Doppler bins), without the DC range bin


def axes_extent(num_range_bins, num_doppler_bins, scale=1):
    """Extent [v_min, v_max, r_min, r_max] of a map for matplotlib.pyplot.imshow. `scale` is the factor
    by which the bins are larger than those of the high-resolution map."""
    bin_range, bin_velocity = RANGE_RESOLUTION_M * scale, VELOCITY_RESOLUTION_MPS * scale
    return [
        bin_velocity * (-num_doppler_bins / 2 - 0.5),
        bin_velocity * (num_doppler_bins / 2 - 0.5),
        0.5 * bin_range,  # the first row is range bin 1 (the DC bin is dropped)
        bin_range * (num_range_bins + 0.5),
    ]


def power_db(rd_map):
    return 20 * np.log10(np.maximum(np.abs(rd_map), 1e-12))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*", "*.npy")))[0]

    frames = np.load(path)
    print(f"{path}: {frames.shape[0]} frames with {frames.shape[1]} chirps and {frames.shape[2]} samples")
    frame = remove_bias(frames[-1])
    frame_low_res = remove_bias(low_resolution(frames[-1]))  # truncate first, then remove the bias

    maps = {
        "High resolution": (range_doppler_map(frame), 1),
        "Low resolution": (range_doppler_map(frame_low_res), 2),
        "Low resolution, zero-padded": (range_doppler_map(frame_low_res, zero_pad_to=frame.shape), 1),
    }
    vmax = power_db(maps["High resolution"][0]).max()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharex=True, sharey=True, constrained_layout=True)
    for ax, (title, (rd_map, scale)) in zip(axes, maps.items()):
        image = ax.imshow(
            power_db(rd_map),
            vmin=vmax - 100,
            vmax=vmax,
            aspect="auto",
            interpolation="none",
            origin="lower",
            extent=axes_extent(*rd_map.shape, scale),
        )
        ax.set_title(f"{title} ({rd_map.shape[0]} x {rd_map.shape[1]} bins)")
        ax.set_xlabel("Velocity (m/s)")
    axes[0].set_ylabel("Range (m)")
    fig.colorbar(image, ax=axes, label="Power (dB)")
    plt.show()
