"""
Tests of the metrics and losses (losses.py) against their formulas, written out in NumPy for small maps.

Notation as in losses.py: a = magnitudes of the high-resolution map, b = magnitudes of the super-resolved map,
<.> = mean over the range-Doppler bins of one example from the minimum range on (configs/config.gin, min_range_m =
0.22 m: the first 5 rows of a map are excluded). Every metric gives one value per example; the evaluation
averages these values over the examples of the test set.
"""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import setup

import gin
import numpy as np
import tensorflow as tf

from evaluation.evaluation import EvalLoop
from losses import CaCfarLoss, LossWrapper
from tests.test_cfar import ca_cfar_noise  # CA-CFAR noise estimate with loops

METRICS = ["rmse_lin", "nmse_db", "lsd", "wlsd", "level_offset_db", "iou_pfa_1e-2", "iou_pfa_1e-3"]  # configs/eval.gin
FIRST_ROW = 5  # first row of the maps at or beyond the minimum range (tests/test_minimum_range.py)
GUARD_CELLS, TRAINING_CELLS, NUM_REFERENCE_CELLS = (2, 2), (5, 5), 200  # CA-CFAR window of the IoU and the losses


def example_maps():
    """
    Complex high-res. maps and magnitudes of 'super-resolved' maps, both (3 examples, 30 range bins, 16 Doppler
    bins, 1): noise with a few targets. The super-resolved maps are the high-res. magnitudes times random factors
    and a different gain for each example, one target is missing and one is added. The first 5 range bins (below
    the minimum range) differ strongly.
    """
    rng = np.random.default_rng(0)
    shape = (3, 30, 16, 1)
    high_res = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    for b in range(3):
        for _ in range(5):
            high_res[b, rng.integers(FIRST_ROW, 30), rng.integers(0, 16), 0] *= 20.0
    super_res = np.abs(high_res) * np.exp(0.3 * rng.standard_normal(shape))
    super_res *= np.array([1.0, 0.7, 1.5]).reshape(3, 1, 1, 1)
    high_res[0, 12, 5, 0] = 25.0  # target that is missing in the super-resolved map
    super_res[0, 12, 5, 0] = 1.0
    super_res[1, 20, 9, 0] = 40.0  # target that is not in the high-res. map
    high_res[:, :FIRST_ROW] *= 30.0  # e.g. the coupling between the antennas
    super_res[:, :FIRST_ROW] *= 0.1
    return high_res.astype(np.complex64), super_res.astype(np.float32)


def cfar_detections(magnitude, rate_fa):
    """hard CA-CFAR mask of one map (range bins, Doppler bins): P > alpha * noise, alpha = N (P_fa^(-1/N) - 1)"""
    power = magnitude**2
    noise, _ = ca_cfar_noise(power, GUARD_CELLS, TRAINING_CELLS)
    alpha = NUM_REFERENCE_CELLS * (rate_fa ** (-1 / NUM_REFERENCE_CELLS) - 1)
    return power > alpha * noise


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transformer, _ = setup(2)  # log10 compression
        cls.high_res, cls.super_res = example_maps()
        # as the Evaluator: all metrics on linear-scale magnitudes (transform_data_back = True)
        cls.loss = LossWrapper(METRICS, [0.0] * len(METRICS), [True] * len(METRICS), cls.transformer)
        # output of a model whose linear-scale magnitudes are super_res
        cls.model_output = cls.transformer.compress(tf.constant(cls.super_res))
        values = cls.loss.per_example_losses(tf.constant(cls.high_res), cls.model_output)
        cls.values = {key: value.numpy() for key, value in zip(cls.loss.keys, values)}
        # the maps from the minimum range on, (example, range bins, Doppler bins), for the formulas
        cls.a = np.abs(cls.high_res)[:, FIRST_ROW:, :, 0].astype(float)
        cls.b = cls.super_res[:, FIRST_ROW:, :, 0].astype(float)

    def assert_values(self, key, expected, rtol=1e-4, atol=0.0):
        self.assertEqual(self.values[key].shape, (3,))  # one value per example
        np.testing.assert_allclose(self.values[key], expected, rtol=rtol, atol=atol, err_msg=key)

    def test_minimum_range(self):
        """the first 5 rows are excluded: e.g. the RMSE over all rows would be 8 to 10 times larger here"""
        self.assertEqual(self.loss.first_row, FIRST_ROW)
        a_all, b_all = np.abs(self.high_res).astype(float), self.super_res.astype(float)
        rmse_all_rows = np.sqrt(np.mean((a_all - b_all) ** 2, axis=(1, 2, 3)))
        self.assertTrue(np.all(rmse_all_rows > 5 * self.values["rmse_lin"]))

    def test_rmse(self):
        """rmse_lin = sqrt(<(a - b)^2>)"""
        expected = [np.sqrt(np.mean((self.a[i] - self.b[i]) ** 2)) for i in range(3)]
        self.assert_values("rmse_lin", expected)

    def test_nmse_db(self):
        """nmse_db = 10 log10(<(a - b)^2> / <a^2>), the negative reconstruction SNR"""
        expected = [10 * np.log10(np.mean((self.a[i] - self.b[i]) ** 2) / np.mean(self.a[i] ** 2)) for i in range(3)]
        self.assert_values("nmse_db", expected)

    def test_lsd(self):
        """lsd = sqrt(<(log10 a - log10 b)^2>)"""
        expected = [np.sqrt(np.mean((np.log10(self.a[i]) - np.log10(self.b[i])) ** 2)) for i in range(3)]
        self.assert_values("lsd", expected)

    def test_weighted_lsd(self):
        """wlsd = sqrt(<W (log10 a - log10 b)^2>), W = ((a + b) / 2)^beta, beta = 0.3"""
        beta = gin.query_parameter("WeightedLsdMetric.exponent_power_law")
        self.assertEqual(beta, 0.3)
        expected = []
        for i in range(3):
            weights = ((self.a[i] + self.b[i]) / 2) ** beta
            expected.append(np.sqrt(np.mean(weights * (np.log10(self.a[i]) - np.log10(self.b[i])) ** 2)))
        self.assert_values("wlsd", expected)

    def test_level_offset_db(self):
        """level_offset_db = <20 log10(b / a)>; about 20 log10 of the gains 1, 0.7 and 1.5 of the examples"""
        expected = [np.mean(20 * np.log10(self.b[i] / self.a[i])) for i in range(3)]
        self.assert_values("level_offset_db", expected, atol=1e-3)
        np.testing.assert_allclose(expected, 20 * np.log10([1.0, 0.7, 1.5]), atol=0.5)

    def test_cfar_iou(self):
        """
        iou = |T_hr and T_sr| / |T_hr or T_sr| with the sets T of the CA-CFAR detections of both maps, for
        P_fa = 1e-2 and 1e-3. The CFAR runs on the maps without the rows below the minimum range (the map is
        mirrored at the first evaluated row).
        """
        for key, rate_fa in (("iou_pfa_1e-2", 1e-2), ("iou_pfa_1e-3", 1e-3)):
            expected = []
            for i in range(3):
                detections_hr = cfar_detections(self.a[i], rate_fa)
                detections_sr = cfar_detections(self.b[i], rate_fa)
                intersection = np.count_nonzero(detections_hr & detections_sr)
                union = np.count_nonzero(detections_hr | detections_sr)
                expected.append(intersection / union)
            self.assert_values(key, expected)
            self.assertTrue(0.0 < min(expected) < 1.0, expected)  # the detections differ, but overlap

    def test_map_with_twice_the_magnitudes(self):
        """
        Known values for b = 2 a: level offset 20 log10(2) = 6.02 dB, LSD log10(2) = 0.301, NMSE 0 dB
        (<(a - 2 a)^2> = <a^2>), RMSE sqrt(<a^2>), wLSD log10(2) sqrt(<(1.5 a)^0.3>), and IoU 1 (the CA-CFAR
        detections do not depend on the scale of the map).
        """
        doubled = self.transformer.compress(tf.constant(2.0 * np.abs(self.high_res)))
        values = self.loss.per_example_losses(tf.constant(self.high_res), doubled)
        values = {key: value.numpy() for key, value in zip(self.loss.keys, values)}
        np.testing.assert_allclose(values["level_offset_db"], 6.0206, atol=1e-3)
        np.testing.assert_allclose(values["lsd"], 0.30103, atol=1e-5)
        np.testing.assert_allclose(values["nmse_db"], 0.0, atol=1e-3)
        np.testing.assert_allclose(values["rmse_lin"], np.sqrt(np.mean(self.a**2, axis=(1, 2))), rtol=1e-4)
        np.testing.assert_allclose(
            values["wlsd"], 0.30103 * np.sqrt(np.mean((1.5 * self.a) ** 0.3, axis=(1, 2))), rtol=1e-4
        )
        np.testing.assert_array_equal(values["iou_pfa_1e-2"], 1.0)
        np.testing.assert_array_equal(values["iou_pfa_1e-3"], 1.0)

    def test_training_losses_and_weighted_sum(self):
        """
        Training losses: 'rmse' on the compressed maps (transform_data_back = False) is the RMSE of the log10
        magnitudes, i.e. the LSD; 'lsd'; 'weighted_lsd' with beta = 0.3. The total loss is the weighted sum of
        the losses of each example.
        """
        self.assertEqual(gin.query_parameter("WeightedLsdLoss.exponent_power_law"), 0.3)
        loss = LossWrapper(["rmse", "lsd", "weighted_lsd"], [1.0, 0.5, 2.0], [False, True, True], self.transformer)
        self.assertEqual(loss.keys, ["rmse_compressed", "lsd", "weighted_lsd"])
        losses = loss.per_example_losses(tf.constant(self.high_res), self.model_output)
        rmse, lsd, weighted_lsd = (value.numpy() for value in losses)
        np.testing.assert_allclose(rmse, self.values["lsd"], rtol=1e-4)
        np.testing.assert_allclose(lsd, self.values["lsd"], rtol=1e-4)
        np.testing.assert_allclose(weighted_lsd, self.values["wlsd"], rtol=1e-4)
        expected = 1.0 * rmse + 0.5 * lsd + 2.0 * weighted_lsd
        np.testing.assert_allclose(loss.weighted_sum(losses).numpy(), expected, rtol=1e-6)

    def test_mean_over_the_examples(self):
        """
        The evaluation (EvalLoop.run, used by the Evaluator for metrics.json and per_example.csv) keeps the value
        of each example and averages over all examples, e.g. the NMSE is the mean of the dB values of the examples.
        Here: 3 examples in batches of 2 and 1; the mean is that of the 3 values, not that of the 2 batch means.
        """

        def identity_model(low_res_comp, training=False):
            """the 'low-res.' maps of the dataset below are the super-resolved maps"""
            return low_res_comp

        info = {"index": np.arange(3), "location": np.zeros(3, dtype=np.int64)}
        maps = (self.super_res.astype(np.complex64), self.high_res, info)
        dataset = tf.data.Dataset.from_tensor_slices(maps).batch(2)
        result = EvalLoop(identity_model, self.transformer, self.loss).run(dataset)
        means = result.mean_losses()
        for key in METRICS:
            per_example = self.values[key]
            np.testing.assert_allclose(result.losses[key], per_example, rtol=1e-4, atol=1e-5, err_msg=key)
            self.assertAlmostEqual(means[key], (per_example[0] + per_example[1] + per_example[2]) / 3, delta=1e-4)
        level_offsets = self.values["level_offset_db"]  # about 0, -3 and 3.5 dB
        mean_of_batch_means = ((level_offsets[0] + level_offsets[1]) / 2 + level_offsets[2]) / 2
        self.assertGreater(abs(means["level_offset_db"] - mean_of_batch_means), 0.5)


class TestCfarLosses(unittest.TestCase):
    """
    CFAR losses (CaCfarLoss) between the soft CA-CFAR masks m of the high-res. map and m_sr of the super-resolved
    map, m = sigmoid(k t3), t3 = ln(P / T), T = alpha * noise (tests/test_cfar.py).
    """

    K_SIGMOID, RATE_FA = 1.0, 1e-2  # as in the experiments (configs/config.gin)

    @classmethod
    def setUpClass(cls):
        setup(2)
        high_res, super_res = example_maps()
        cls.a, cls.b = np.abs(high_res), super_res  # (3, 30, 16, 1), all range bins
        alpha = NUM_REFERENCE_CELLS * (cls.RATE_FA ** (-1 / NUM_REFERENCE_CELLS) - 1)

        def sigmoid_arguments(magnitudes):
            """k t3 = k ln(P / T) of each map, (3, 30, 16)"""
            arguments = []
            for magnitude in magnitudes[:, :, :, 0].astype(float):
                power = magnitude**2
                noise, _ = ca_cfar_noise(power, GUARD_CELLS, TRAINING_CELLS)
                arguments.append(cls.K_SIGMOID * np.log(power / (alpha * noise)))
            return np.stack(arguments)

        cls.z, cls.z_sr = sigmoid_arguments(cls.a), sigmoid_arguments(cls.b)
        cls.m, cls.m_sr = 1 / (1 + np.exp(-cls.z)), 1 / (1 + np.exp(-cls.z_sr))

    def loss(self, loss_type, **options):
        loss = CaCfarLoss(
            True,
            guard_cells=GUARD_CELLS,
            training_cells=TRAINING_CELLS,
            rate_fa=self.RATE_FA,
            k_sigmoid=self.K_SIGMOID,
            variant=3,
            loss_type=loss_type,
            **{"omit_sigmoid": False, "pos_weight": None, **options},
        )
        return loss.compute_loss(tf.constant(self.a), tf.constant(self.b)).numpy()

    def test_bce(self):
        """binary cross entropy: <-m ln(m_sr) - (1 - m) ln(1 - m_sr)>"""
        m, m_sr = self.m, self.m_sr
        expected = np.mean(-m * np.log(m_sr) - (1 - m) * np.log(1 - m_sr), axis=(1, 2))
        np.testing.assert_allclose(self.loss("bce"), expected, rtol=1e-4)

    def test_balanced_bce(self):
        """
        class-balanced binary cross entropy (docstring of CaCfarLoss). The classes are the hard CA-CFAR decisions
        of the high-res. map: target H1 (P > T, i.e. k t3 > 0 and m > 0.5) and no target H0. With the weights
        w = w+ in the bins of H1 and w = 1 in the bins of H0,

            sum(w (-m ln(m_sr) - (1 - m) ln(1 - m_sr))) / sum(w),

        with a given w+ or, 'balanced', w+ = (bins of H0) / (bins of H1) of each map (both classes get the same
        total weight)
        """
        m, m_sr = self.m, self.m_sr
        target = (self.z > 0).astype(float)  # H1
        power = self.a[..., 0].astype(float) ** 2
        alpha = NUM_REFERENCE_CELLS * (self.RATE_FA ** (-1 / NUM_REFERENCE_CELLS) - 1)
        for k in range(len(power)):  # the same bins as the hard mask P > T
            noise, _ = ca_cfar_noise(power[k], GUARD_CELLS, TRAINING_CELLS)
            np.testing.assert_array_equal(target[k], power[k] > alpha * noise)
        num_target = target.sum(axis=(1, 2), keepdims=True)
        self.assertTrue(np.all(num_target > 0) and np.all(num_target < target[0].size))  # both classes in each map
        balanced = (target[0].size - num_target) / num_target
        cross_entropy = -m * np.log(m_sr) - (1 - m) * np.log(1 - m_sr)
        for pos_weight, w_plus in ((4.0, 4.0), ("balanced", balanced)):
            w = w_plus * target + (1 - target)
            expected = np.sum(w * cross_entropy, axis=(1, 2)) / np.sum(w, axis=(1, 2))
            np.testing.assert_allclose(self.loss("bce", pos_weight=pos_weight), expected, rtol=1e-4)
            if pos_weight == "balanced":  # the total weights of both classes are equal
                np.testing.assert_allclose(np.sum(w * target, axis=(1, 2)), np.sum(w * (1 - target), axis=(1, 2)))

    def test_mse(self):
        """mean squared error: <(m - m_sr)^2>; without the sigmoid: <(k t3 - k t3_sr)^2>"""
        expected = np.mean((self.m - self.m_sr) ** 2, axis=(1, 2))
        np.testing.assert_allclose(self.loss("mse"), expected, rtol=1e-4)
        expected = np.mean((self.z - self.z_sr) ** 2, axis=(1, 2))
        np.testing.assert_allclose(self.loss("mse", omit_sigmoid=True), expected, rtol=1e-4)

    def kl_divergence(self):
        """sum(m' ln(m' / m_sr')) with the masks normalized to the sum 1 (m', m_sr')"""
        p = self.m / np.sum(self.m, axis=(1, 2), keepdims=True)
        q = self.m_sr / np.sum(self.m_sr, axis=(1, 2), keepdims=True)
        return np.sum(p * np.log(p / q), axis=(1, 2))

    def test_kld(self):
        """Kullback-Leibler divergence between the normalized masks (docstring of CaCfarLoss): sum over the bins"""
        np.testing.assert_allclose(self.loss("kl_div"), self.kl_divergence(), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
