"""
Cell-averaging CFAR (CA-CFAR) for range-Doppler maps.

All functions take magnitudes y_amp of shape (batch, range bins, Doppler bins, 1). The reference cells of a cell
under test (CUT) form a rectangular band of width training_cells (range, Doppler) around a band of guard cells
of width guard_cells around the CUT. At the borders, the map is extended by mirroring. training_cells must be at
least 1 along both axes (a window along one axis only is not supported).
"""

import numpy as np
import tensorflow as tf

import utils.helpers as hlp


def ca_cfar_alpha(num_reference_cells, rate_fa):
    """
    CFAR constant alpha: the threshold alpha * (mean power of the reference cells) gives the false-alarm rate
    rate_fa for exponentially distributed noise power (square-law detector).
    """
    return num_reference_cells * (rate_fa ** (-1 / num_reference_cells) - 1)


def _reference_sum_fn(guard_cells, training_cells):
    """
    Returns a function that maps y_amp to (power, sum of the power over the reference cells of each bin), and
    the number of reference cells.
    """
    G_r, G_d = guard_cells
    T_r, T_d = training_cells
    kernel_shape = (2 * (T_r + G_r) + 1, 2 * (T_d + G_d) + 1)
    num_reference_cells = kernel_shape[0] * kernel_shape[1] - (2 * G_r + 1) * (2 * G_d + 1)
    kernel = np.ones(kernel_shape)
    kernel[T_r:-T_r, T_d:-T_d] = 0  # guard cells and CUT
    kernel = tf.constant(kernel[..., np.newaxis, np.newaxis], dtype=tf.float32)
    paddings = tf.constant([[0, 0], [T_r + G_r, T_r + G_r], [T_d + G_d, T_d + G_d], [0, 0]])  # output size = map size

    def reference_sum_fn(y_amp):
        power = tf.square(y_amp)
        padded = tf.pad(power, paddings, mode="REFLECT")
        return power, tf.nn.conv2d(padded, filters=kernel, strides=1, padding="VALID")

    return reference_sum_fn, num_reference_cells


def get_ca_cfar_noise_fn(guard_cells, training_cells):
    """
    Returns a function that maps y_amp to (power, noise), where power = y_amp^2 and noise is the CA-CFAR
    estimate of the noise power (mean power of the reference cells) of each bin, and the number of reference cells.
    """
    reference_sum_fn, num_reference_cells = _reference_sum_fn(guard_cells, training_cells)

    def ca_cfar_noise_fn(y_amp):
        power, reference_sum = reference_sum_fn(y_amp)
        return power, reference_sum / num_reference_cells

    return ca_cfar_noise_fn, num_reference_cells


def get_ca_cfar_fn(
    mask_type, guard_cells, training_cells, rate_fa, k_sigmoid=10.0, variant=3, logits=False, bool_hard_mask=False
):
    """
    Returns a function that maps y_amp to a CFAR mask, with the power P = y_amp^2 and the threshold
    T = alpha * (mean power of the reference cells), alpha for the false-alarm rate rate_fa.

    Args:
        mask_type: 'hard': mask = (P > T), float (bool with bool_hard_mask)
                   'soft': differentiable mask = sigmoid(k_sigmoid * t), with t = P - T (variant 1),
                   P / T - 1 (variant 2) or log(P / T) (variant 3)
        logits: return k_sigmoid * t instead of the soft mask
    """
    if mask_type not in ["hard", "soft"]:
        raise ValueError(f"Only mask types 'hard' or 'soft' allowed! You supplied {mask_type}")
    if k_sigmoid <= 0:
        raise ValueError("k_sigmoid must be greater than zero!")
    if variant not in [1, 2, 3]:
        raise ValueError("Invalid variant! Must be 1, 2 or 3.")

    reference_sum_fn, num_train_cells = _reference_sum_fn(guard_cells, training_cells)
    alpha = ca_cfar_alpha(num_train_cells, rate_fa)
    epsilon = 1e-8

    def ca_cfar_fn(y_amp):
        y_power, reference_sum = reference_sum_fn(y_amp)
        threshold = alpha / num_train_cells * reference_sum
        if mask_type == "hard":
            mask = y_power > threshold
            return mask if bool_hard_mask else tf.cast(mask, tf.float32)
        if variant == 1:
            t = y_power - threshold
        elif variant == 2:
            t = tf.divide(y_power, threshold + epsilon) - 1.0
        else:
            t = hlp.ln_clamped(y_power, epsilon) - hlp.ln_clamped(threshold, epsilon)
        return k_sigmoid * t if logits else tf.sigmoid(k_sigmoid * t)

    return ca_cfar_fn
