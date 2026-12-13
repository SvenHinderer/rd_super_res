"""Tests of the non-learned baselines (models/baselines.py)."""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import high_res_maps, low_res_maps, setup, targets

import numpy as np
import tensorflow as tf

from models.baselines import interpolation_upsampling, resize_to_bins
from utils.range_doppler import FIRST_RANGE_BIN


def peak_position(values):
    """sub-bin position of the maximum of a 1D array (parabola through the maximum and its neighbors)"""
    k = int(np.argmax(values))
    a, b, c = values[k - 1], values[k], values[k + 1]
    return k + 0.5 * (a - c) / (a - 2 * b + c)


def keys_cubic(t):
    """kernel of the bicubic interpolation (Keys, a = -0.5)"""
    t = np.abs(t)
    return np.where(t <= 1, 1.5 * t**3 - 2.5 * t**2 + 1, np.where(t < 2, -0.5 * t**3 + 2.5 * t**2 - 4 * t + 2, 0.0))


def lanczos(a):
    """Lanczos kernel with a lobes, sinc(t) sinc(t / a) for |t| < a"""
    return lambda t: np.where(np.abs(t) < a, np.sinc(t) * np.sinc(t / a), 0.0)


# method -> (kernel, radius in samples)
KERNELS = {
    "bicubic": (keys_cubic, 2),
    "bilinear": (lambda t: np.maximum(1 - np.abs(t), 0.0), 1),
    "lanczos3": (lanczos(3), 3),
    "lanczos5": (lanczos(5), 5),
}


def interpolate_1d(samples, positions, method="bicubic"):
    """
    interpolation of `samples` at `positions` (in samples, inside the support of the kernel) with the kernel of
    `method`, weights normalized to the sum 1 as in tf.raw_ops.ScaleAndTranslate
    """
    kernel, radius = KERNELS[method]
    out = np.zeros(len(positions))
    for o, p in enumerate(positions):
        ks = np.arange(int(np.floor(p)) - radius + 1, int(np.floor(p)) + radius + 1)
        weights = kernel(p - ks)
        out[o] = np.sum(weights * samples[ks]) / np.sum(weights)
    return out


def extend(x, radius):
    """
    Continue a map x (n range bins 1 ... n without the DC bin, n = Nyquist bin; m Doppler bins, zero velocity at
    bin m / 2) by `radius` bins on all sides as the magnitude spectrum of a real signal continues:
    |X(-k, l)| = |X(k, -l)|, period 2 n in range and m in Doppler. The unknown DC bin is replaced by bin 1.
    """
    n, m = x.shape
    opposite = (m - np.arange(m)) % m  # Doppler bin of the opposite velocity
    rows = []
    for row in range(-radius, n + radius):
        k = row + 1  # range bin of the row
        if k == 0:
            rows.append(x[0])  # DC replaced by bin 1
        elif k < 0:
            rows.append(x[-k - 1, opposite])  # bin -|k|
        elif k > n:
            rows.append(x[2 * n - k - 1, opposite])  # bin n + j = bin -(n - j)
        else:
            rows.append(x[k - 1])
    extended = np.stack(rows)
    return np.concatenate([extended[:, -radius:], extended, extended[:, :radius]], axis=1)


class TestResizeToBins(unittest.TestCase):
    def test_low_res_bins_are_kept(self):
        """
        the output at the high-res. bin of each low-res. bin equals the input (interpolating kernel, no shift):
        low-res. row i (range bin i + 1) is high-res. row f (i + 1) - 1, low-res. Doppler bin j is high-res. bin f j
        """
        self.assertEqual(FIRST_RANGE_BIN, 1)
        rng = np.random.default_rng(0)
        for method in KERNELS:
            for factor in (2, 4):
                x = rng.standard_normal((2, 256 // factor, 64 // factor, 1)).astype(np.float32)
                y = resize_to_bins(tf.constant(x), [256, 64], method).numpy()
                np.testing.assert_allclose(y[:, factor - 1 :: factor, ::factor], x, atol=1e-5, err_msg=method)

    def test_extension_is_the_spectrum_of_a_real_signal(self):
        """
        the continuation of the map (`extend`) equals the magnitude spectrum of a real frame at the range bins
        below zero and beyond the Nyquist bin (all rows except the replaced DC bin)
        """
        rng = np.random.default_rng(3)
        num_samples, num_chirps, radius = 32, 8, 5
        frame = rng.standard_normal((num_chirps, num_samples))
        # (range bin, Doppler bin) for all range bins 0 ... num_samples - 1, zero velocity at bin num_chirps / 2
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(frame).T, axes=1))
        n = num_samples // 2
        extended = extend(spectrum[1 : n + 1], radius)[:, radius:-radius]
        bins = np.arange(-radius + 1, n + radius + 1)  # range bins of the rows of `extended`
        true = spectrum[bins % num_samples]
        not_dc = bins != 0
        np.testing.assert_allclose(extended[not_dc], true[not_dc], atol=1e-12)

    def test_against_separable_reference(self):
        """
        resize_to_bins equals a separable interpolation (each kernel) of the continued map (`extend`) at the
        frequencies of the high-res. bins: range row o at low-res. row (o + 1) / f - 1, Doppler bin o at o / f
        """
        rng = np.random.default_rng(1)
        for method, (_, radius) in KERNELS.items():
            for factor in (2, 4):
                n, m = 256 // factor, 64 // factor
                x = rng.standard_normal((n, m))
                y = resize_to_bins(tf.constant(x[None, ..., None], tf.float32), [256, 64], method).numpy()[0, ..., 0]

                extended = extend(x, radius)
                positions_range = (np.arange(256) + 1) / factor - 1 + radius
                positions_doppler = np.arange(64) / factor + radius
                rows = np.stack([interpolate_1d(column, positions_range, method) for column in extended.T], axis=1)
                reference = np.stack([interpolate_1d(row, positions_doppler, method) for row in rows])
                np.testing.assert_allclose(y, reference, atol=1e-4, err_msg=f"{method}, factor {factor}")

    def test_doppler_is_periodic(self):
        """
        a circular shift of the input by one Doppler bin shifts the output circularly by f bins, in all rows that
        do not depend on the mirrored range bins (those have the opposite Doppler sign and shift the other way)
        """
        rng = np.random.default_rng(2)
        x = rng.standard_normal((1, 128, 32, 1)).astype(np.float32)
        for method, (_, radius) in KERNELS.items():
            y = resize_to_bins(tf.constant(x), [256, 64], method).numpy()
            y_shifted = resize_to_bins(tf.constant(np.roll(x, 1, axis=2)), [256, 64], method).numpy()
            inner = slice(2 * radius, 256 - 2 * radius)  # the kernel covers only rows of the input
            np.testing.assert_allclose(y_shifted[:, inner], np.roll(y, 2, axis=2)[:, inner], atol=1e-5, err_msg=method)


class TestInterpolationModel(unittest.TestCase):
    def test_no_bias_of_peak_positions(self):
        """
        Peaks of off-grid targets in the interpolated map lie at the positions of the high-res. map on average.
        """
        rng = np.random.default_rng(3)
        for factor in (2, 4):
            tr, info = setup(factor, zero_padding=False)
            model = interpolation_upsampling(tr)
            errors = []
            for _ in range(20):
                d, r = rng.uniform(-20, 20), rng.uniform(40, 200)
                frame = targets([1.0], [d], [r], [rng.uniform(0, 2 * np.pi)])[None]
                lr = tf.constant(low_res_maps(frame, info))  # bins of the low-res. frame (no zero-padding)
                self.assertEqual(lr.shape[1:3], (256 // factor, 64 // factor))
                out = tr.backward(model(tr.forward(lr))).numpy()[0, :, :, 0]
                hr = np.abs(high_res_maps(frame)[0, :, :, 0])
                i, j = np.unravel_index(np.argmax(hr), hr.shape)
                db_out, db_hr = 20 * np.log10(out), 20 * np.log10(hr)
                errors.append(
                    (
                        peak_position(db_out[:, j]) - peak_position(db_hr[:, j]),
                        peak_position(db_out[i]) - peak_position(db_hr[i]),
                    )
                )
            bias = np.mean(errors, axis=0)
            self.assertLess(np.max(np.abs(bias)), 0.15, f"factor {factor}: mean offset (range, Doppler) {bias} bins")


if __name__ == "__main__":
    unittest.main()
