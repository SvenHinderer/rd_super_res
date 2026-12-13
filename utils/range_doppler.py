import gin
import numpy as np
import tensorflow as tf

# The range bin at zero frequency (DC) is dropped (see rD_processing): row i of a range-Doppler map is range
# bin i + FIRST_RANGE_BIN, at the range (i + FIRST_RANGE_BIN) * range resolution.
FIRST_RANGE_BIN = 1


def first_evaluated_row(min_range_m, range_resolution_m):
    """
    Index of the first row of a map whose range is at least min_range_m. The rows before it (the coupling
    between the transmit and receive antennas at the shortest ranges) are excluded from all losses and metrics.
    """
    if not min_range_m:
        return 0
    # - 1e-9: a min_range_m at a bin is not rounded up to the next bin by floating-point errors
    return max(0, int(np.ceil(min_range_m / range_resolution_m - 1e-9)) - FIRST_RANGE_BIN)


@gin.configurable
def rD_processing(cube, whether_fftshift, zero_paddings=None):
    """
    Complex range-Doppler maps of real-valued time-domain radar frames.

    Args:
        cube: float tensor (num_frames, num_chirps, num_samples), the baseband signal without bias, fast time last
        whether_fftshift: if True, shift the Doppler axis so that zero velocity is in the center
        zero_paddings: None or dict {"samples": [before, after], "chirps": [before, after]}, the number of zeros
            added along fast time / slow time after the window and before the FFT, to compute the low-resolution
            map on the high-resolution grid

    Returns:
        complex tensor (num_range_bins, num_doppler_bins, num_frames), the frames as channels. The range bins are
        1 ... N / 2 (N: number of samples with the zero-padding, N / 2: Nyquist frequency). The DC bin is dropped
        (FIRST_RANGE_BIN), so that the number of range bins is a power of two; it lies in the coupling between
        the transmit and receive antennas, which is excluded from the evaluation anyway.
    """

    num_samples = tf.shape(cube)[2]
    num_chirps = tf.shape(cube)[1]

    # The windows span the recorded samples only, not the zero-padding.
    range_window = tf.signal.hamming_window(num_samples)
    doppler_window = tf.signal.hamming_window(num_chirps)

    # range FFT (real-valued input -> only non-negative frequencies)
    cube_windowed = cube * range_window
    if zero_paddings is not None:
        cube_windowed = tf.pad(cube_windowed, [[0, 0], [0, 0], zero_paddings["samples"]])
    rfft = tf.signal.rfft(cube_windowed)

    # (frames, chirps, range bins) -> (frames, range bins, chirps)
    rfft = tf.transpose(rfft, perm=[0, 2, 1])

    # Doppler FFT
    rfft = tf.complex(tf.math.real(rfft) * doppler_window, tf.math.imag(rfft) * doppler_window)
    if zero_paddings is not None:
        rfft = tf.pad(rfft, [[0, 0], [0, 0], zero_paddings["chirps"]])
    rD = tf.signal.fft(rfft)

    rD = rD[:, FIRST_RANGE_BIN:, :]  # drop the DC bin
    if whether_fftshift:
        rD = tf.signal.fftshift(rD, 2)

    return tf.transpose(rD, perm=[1, 2, 0])  # frames as channels
