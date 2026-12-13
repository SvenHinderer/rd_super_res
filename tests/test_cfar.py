"""
Tests of the cell-averaging CFAR (cfar.py) against loops written out in NumPy and against its theory.

CA-CFAR on the power P = |x|^2 of each bin (cell under test, CUT) of a range-Doppler map:

    detection if  P > T = alpha * noise,     noise = mean power of the N reference cells of the CUT,
    alpha = N (P_fa^(-1 / N) - 1)

The reference cells are the bins at most guard + training cells from the CUT in range and in Doppler, without
the CUT and the guard cells (the bins at most guard cells from the CUT in both axes). At the borders, the map is
continued by mirroring.
"""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
import tests.helpers  # for this effect only, nothing of it is used here

import numpy as np
import tensorflow as tf

from cfar import ca_cfar_alpha, get_ca_cfar_fn, get_ca_cfar_noise_fn

# window of all CFAR detectors of the evaluation and of the CFAR losses (configs/eval.gin, configs/config.gin):
# width of the bands of guard cells and of training (reference) cells in (range, Doppler); 200 reference cells
GUARD_CELLS, TRAINING_CELLS = (2, 2), (5, 5)


def mirrored(index, size):
    """
    Index of the bin that stands at `index` if a map with the bins 0 ... size - 1 is mirrored about its first and
    about its last bin (which are not repeated): -1 -> 1, -2 -> 2, size -> size - 2, size + 1 -> size - 3.
    """
    if index < 0:
        return -index
    if index >= size:
        return 2 * (size - 1) - index
    return index


def ca_cfar_noise(power, guard_cells, training_cells):
    """
    CA-CFAR noise estimate of each bin of one map `power` (range bins, Doppler bins) with loops over the bins and
    over their reference cells. Returns the estimates and the number of reference cells.
    """
    num_range, num_doppler = power.shape
    (guard_r, guard_d), (training_r, training_d) = guard_cells, training_cells
    noise = np.zeros((num_range, num_doppler))
    for i in range(num_range):
        for j in range(num_doppler):
            total, num_reference_cells = 0.0, 0
            for di in range(-(guard_r + training_r), guard_r + training_r + 1):
                for dj in range(-(guard_d + training_d), guard_d + training_d + 1):
                    if abs(di) <= guard_r and abs(dj) <= guard_d:
                        continue  # cell under test and guard cells
                    total += power[mirrored(i + di, num_range), mirrored(j + dj, num_doppler)]
                    num_reference_cells += 1
            noise[i, j] = total / num_reference_cells
    return noise, num_reference_cells


def example_maps(seed, batch=2, shape=(24, 20)):
    """magnitudes (batch, range bins, Doppler bins, 1) of complex Gaussian noise with a few strong bins (targets)"""
    rng = np.random.default_rng(seed)
    maps = rng.standard_normal((batch, *shape, 1)) + 1j * rng.standard_normal((batch, *shape, 1))
    for b in range(batch):
        for _ in range(6):
            maps[b, rng.integers(0, shape[0]), rng.integers(0, shape[1]), 0] *= 20.0
    return np.abs(maps).astype(np.float32)


def sigmoid(x):
    """1 / (1 + exp(-x)), written with tanh so that exp does not overflow for large negative x"""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class TestNoiseEstimate(unittest.TestCase):
    def test_noise_estimate_equals_loops(self):
        """
        The noise estimate of every bin (also at the borders, where the reference window leaves the map) equals
        the mean power of its reference cells, computed with loops. The second window has different widths in
        range and Doppler (guard 1 and 2, training 3 and 4 cells): the axes are not swapped.
        """
        amplitude = example_maps(seed=1)
        for guard_cells, training_cells, expected_cells in (((2, 2), (5, 5), 200), ((1, 2), (3, 4), 102)):
            noise_fn, num_reference_cells = get_ca_cfar_noise_fn(guard_cells, training_cells)
            power, noise = noise_fn(tf.constant(amplitude))
            self.assertEqual(num_reference_cells, expected_cells)
            np.testing.assert_allclose(power.numpy(), amplitude**2, rtol=1e-6)
            for b in range(amplitude.shape[0]):
                expected, counted_cells = ca_cfar_noise(
                    amplitude[b, :, :, 0].astype(float) ** 2, guard_cells, training_cells
                )
                self.assertEqual(counted_cells, expected_cells)
                np.testing.assert_allclose(noise.numpy()[b, :, :, 0], expected, rtol=1e-5)

    def test_reference_cells_at_the_borders(self):
        """
        Mirroring at the borders, shown with maps that contain a single bin with the power 1 (guard cells 2,
        training cells 5, i.e. the reference window reaches 7 bins, 200 reference cells):

          * CUT in the first range bin, power in range bin 4 of the same Doppler bin: the bin is a reference cell
            twice, at the offset +4 and, mirrored, at the offset -4: noise = 2 / 200.
          * Near a border, the CUT is one of its own reference cells: for the CUT in range bin 2, the offset -4
            is the mirrored range bin 2, the CUT itself: noise = 1 / 200 for a map that is empty except the CUT.
            This holds for the range bins 2 and 3 (offsets -4 and -6; the offset -2 of bin 1 is a guard cell) and
            in the same way at the last range bins and at both ends of the Doppler axis.
          * Away from the borders, the CUT is not among its reference cells: noise = 0.
        """
        noise_fn, _ = get_ca_cfar_noise_fn(GUARD_CELLS, TRAINING_CELLS)

        def noise_of_single_bin(position):
            amplitude = np.zeros((1, 24, 20, 1), dtype=np.float32)
            amplitude[0, position[0], position[1], 0] = 1.0
            return noise_fn(tf.constant(amplitude))[1].numpy()[0, :, :, 0]

        self.assertAlmostEqual(noise_of_single_bin((4, 10))[0, 10], 2 / 200, places=7)
        for position in ((2, 10), (3, 10), (24 - 3, 10), (24 - 4, 10), (12, 2), (12, 3), (12, 20 - 3), (12, 20 - 4)):
            self.assertAlmostEqual(noise_of_single_bin(position)[position], 1 / 200, places=7, msg=f"CUT {position}")
        for position in ((0, 10), (1, 10), (4, 10), (12, 10), (12, 0), (12, 1), (12, 4)):
            self.assertEqual(noise_of_single_bin(position)[position], 0.0, f"CUT {position}")


class TestThreshold(unittest.TestCase):
    def test_threshold_factor(self):
        """
        alpha = N (P_fa^(-1 / N) - 1). For complex Gaussian noise, the power of a bin is exponentially distributed
        with mean sigma^2: P(P > T) = exp(-T / sigma^2). With the threshold T = alpha / N * (sum Z of the powers
        of N independent reference cells), averaging exp(-alpha Z / (N sigma^2)) over Z gives the false-alarm rate

            P_fa = (1 + alpha / N)^(-N),

        independent of sigma^2 (constant false-alarm rate). For N -> infinity, alpha -> -ln(P_fa), the threshold
        for a known noise power.
        """
        self.assertAlmostEqual(ca_cfar_alpha(200, 1e-3), 200 * (1e-3 ** (-1 / 200) - 1), places=12)
        self.assertAlmostEqual(ca_cfar_alpha(200, 1e-3), 7.0284, places=4)
        for rate_fa in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):  # the rates of the IoU metrics and of the detection evaluation
            alpha = ca_cfar_alpha(200, rate_fa)
            self.assertAlmostEqual((1 + alpha / 200) ** (-200) / rate_fa, 1.0, places=9)
            self.assertGreater(alpha, -np.log(rate_fa))  # an estimated noise power needs a higher threshold
            self.assertAlmostEqual(ca_cfar_alpha(1e9, rate_fa), -np.log(rate_fa), places=4)

    def test_hard_mask(self):
        """hard mask = (P > alpha * noise) with the noise estimate of the loops; as float (1.0, 0.0) or as bool"""
        amplitude = example_maps(seed=2)
        rate_fa = 1e-2
        mask = get_ca_cfar_fn("hard", GUARD_CELLS, TRAINING_CELLS, rate_fa)(tf.constant(amplitude)).numpy()
        mask_bool = get_ca_cfar_fn("hard", GUARD_CELLS, TRAINING_CELLS, rate_fa, bool_hard_mask=True)(
            tf.constant(amplitude)
        ).numpy()
        alpha = 200 * (rate_fa ** (-1 / 200) - 1)
        for b in range(amplitude.shape[0]):
            power = amplitude[b, :, :, 0].astype(float) ** 2
            noise, _ = ca_cfar_noise(power, GUARD_CELLS, TRAINING_CELLS)
            expected = power > alpha * noise
            self.assertGreaterEqual(expected.sum(), 3)  # the targets, except those close to another one
            np.testing.assert_array_equal(mask[b, :, :, 0], expected.astype(np.float32))
            np.testing.assert_array_equal(mask_bool[b, :, :, 0], expected)

    def test_false_alarm_rate_on_complex_gaussian_noise(self):
        """
        On maps of complex Gaussian noise (square-law detector: P = |x|^2), the fraction of detections equals the
        design false-alarm rate, for any noise power. Counted over the n bins whose reference window lies inside
        the map (independent reference cells, as assumed by the formula of alpha), in 256 maps of the size of the
        dataset (256 x 64). Tolerance: 5 standard deviations sqrt(n P_fa) of the number of false alarms (3 % for
        P_fa = 1e-2, 9 % for 1e-3).
        """
        num_batches, batch, noise_power = 4, 64, 7.0
        for rate_fa in (1e-2, 1e-3):
            cfar_fn = get_ca_cfar_fn("hard", GUARD_CELLS, TRAINING_CELLS, rate_fa, bool_hard_mask=True)
            rng = np.random.default_rng(3)
            false_alarms, num_bins = 0, 0
            for _ in range(num_batches):
                noise = rng.standard_normal((batch, 256, 64, 1)) + 1j * rng.standard_normal((batch, 256, 64, 1))
                noise *= np.sqrt(noise_power / 2)  # mean of |x|^2 = noise_power
                mask = cfar_fn(tf.constant(np.abs(noise), tf.float32)).numpy()
                inside = mask[:, 7:-7, 7:-7]  # the reference window reaches 2 + 5 = 7 bins
                false_alarms += np.count_nonzero(inside)
                num_bins += inside.size
            expected = num_bins * rate_fa
            self.assertLess(abs(false_alarms - expected), 5 * np.sqrt(expected), f"rate {rate_fa}: {false_alarms}")


class TestSoftMasks(unittest.TestCase):
    def setUp(self):
        self.amplitude = example_maps(seed=4)
        self.rate_fa = 1e-2
        power = self.amplitude[:, :, :, 0].astype(float) ** 2
        alpha = 200 * (self.rate_fa ** (-1 / 200) - 1)
        threshold = np.stack([alpha * ca_cfar_noise(p, GUARD_CELLS, TRAINING_CELLS)[0] for p in power])
        # argument t of the sigmoid of the three variants
        self.t = {1: power - threshold, 2: power / threshold - 1.0, 3: np.log(power / threshold)}
        self.hard = (power > threshold).astype(float)

    def soft_mask(self, variant, k_sigmoid, logits=False):
        cfar_fn = get_ca_cfar_fn(
            "soft", GUARD_CELLS, TRAINING_CELLS, self.rate_fa, k_sigmoid=k_sigmoid, variant=variant, logits=logits
        )
        return cfar_fn(tf.constant(self.amplitude)).numpy()[:, :, :, 0]

    def test_soft_masks(self):
        """
        soft mask = sigmoid(k t) with t1 = P - T, t2 = P / T - 1, t3 = ln(P / T) (variants 1, 2, 3); with
        logits = True, the argument k t of the sigmoid is returned. t3 = 0, i.e. mask = 0.5, at P = T.
        """
        for variant in (1, 2, 3):
            for k_sigmoid in (1.0, 10.0):
                expected = sigmoid(k_sigmoid * self.t[variant])
                np.testing.assert_allclose(self.soft_mask(variant, k_sigmoid), expected, atol=1e-4)
            logits = self.soft_mask(variant, 10.0, logits=True)
            np.testing.assert_allclose(logits, 10.0 * self.t[variant], rtol=1e-4, atol=1e-3)

    def test_soft_masks_approach_the_hard_mask(self):
        """
        The soft mask is above 0.5 exactly where the hard mask is 1 (for every steepness k > 0), its mean
        difference to the hard mask becomes smaller with increasing k, and for a very steep sigmoid (k = 1e6) it
        equals the hard mask.
        """
        for variant in (1, 2, 3):
            differences = []
            for k_sigmoid in (1.0, 10.0, 100.0, 1000.0):
                soft = self.soft_mask(variant, k_sigmoid)
                np.testing.assert_array_equal(soft > 0.5, self.hard == 1.0)
                differences.append(np.mean(np.abs(soft - self.hard)))
            self.assertEqual(differences, sorted(differences, reverse=True), f"variant {variant}")
            self.assertGreater(differences[0], 10 * differences[-1], f"variant {variant}")
            self.assertLess(differences[-1], 1e-3, f"variant {variant}")
            np.testing.assert_allclose(self.soft_mask(variant, 1e6), self.hard, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
