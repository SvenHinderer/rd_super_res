"""
Tests of the minimum range (configs/config.gin, min_range_m): the range bins below it, which contain the coupling
between the transmit and receive antennas, are removed from both maps before all losses, metrics and the detection.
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

from evaluation.detection import DetectionEvaluator
from losses import LossWrapper
from utils.range_doppler import FIRST_RANGE_BIN, first_evaluated_row

# losses as used in the experiments (name, transform_data_back), and the metrics of the evaluation
TRAINING_LOSSES = [("rmse", False), ("weighted_lsd", True), ("ca_cfar", True)]  # "lsd" is also a metric


def random_maps(rng, batch=2, shape=(256, 64)):
    """complex maps with a few strong peaks (targets for the CFAR) on a noise floor"""
    maps = rng.standard_normal((batch, *shape, 1)) + 1j * rng.standard_normal((batch, *shape, 1))
    for b in range(batch):
        for _ in range(20):
            maps[b, rng.integers(0, shape[0]), rng.integers(0, shape[1]), 0] *= 30.0
    return maps.astype(np.complex64)


class TestFirstEvaluatedRow(unittest.TestCase):
    def test_values(self):
        """row i is at the range (i + FIRST_RANGE_BIN) dr; the first evaluated row is the first one at >= min_range_m"""
        dr = 299792458.0 / (2 * 4e9)  # 3.747 cm
        self.assertEqual(FIRST_RANGE_BIN, 1)
        self.assertEqual(first_evaluated_row(0.22, dr), 5)  # row 5 = range bin 6 = 22.5 cm
        self.assertEqual(first_evaluated_row(0.22, 2 * dr), 2)  # factor 2 without zero-padding: lr bin 3 = 22.5 cm
        self.assertEqual(first_evaluated_row(0.22, 4 * dr), 1)  # factor 4 without zero-padding: lr bin 2 = 30 cm
        self.assertEqual(first_evaluated_row(0.2, dr), 5)
        self.assertEqual(first_evaluated_row(0.03, dr), 0)
        self.assertEqual(first_evaluated_row(None, dr), 0)
        self.assertEqual(first_evaluated_row(0.0, dr), 0)

    def test_configuration(self):
        tr, _ = setup(2)
        self.assertAlmostEqual(gin.query_parameter("%min_range_m"), 0.22)
        self.assertEqual(LossWrapper(["lsd"], [1.0], [True], tr).first_row, 5)


class TestLossesIgnoreTheShortRanges(unittest.TestCase):
    def test_losses_and_metrics(self):
        """the rows below the minimum range change no loss and no metric, the first evaluated row changes all"""
        tr, _ = setup(2)
        metrics = [(name, True) for name in gin.query_parameter("Evaluator.metric_names")]
        names, transform_back = zip(*(TRAINING_LOSSES + metrics))
        loss = LossWrapper(list(names), [1.0] * len(names), list(transform_back), tr)
        first_row = loss.first_row
        self.assertEqual(first_row, 5)

        rng = np.random.default_rng(0)
        y_true = random_maps(rng)
        # overlapping detections
        y_pred = (y_true * (1.0 + 0.3 * rng.standard_normal(y_true.shape))).astype(np.complex64)
        base = [v.numpy() for v in loss.per_example_losses(tf.constant(y_true), tr.forward(tf.constant(y_pred)))]

        def changed(rows):
            true, pred = y_true.copy(), y_pred.copy()
            true[:, rows] *= 100.0  # e.g. the antenna coupling
            pred[:, rows] *= 0.01
            values = loss.per_example_losses(tf.constant(true), tr.forward(tf.constant(pred)))
            return {key: not np.allclose(v.numpy(), b, rtol=1e-6) for key, v, b in zip(loss.keys, values, base)}

        self.assertFalse(any(changed(slice(0, first_row)).values()), "rows below the minimum range")
        unchanged = [key for key, is_changed in changed(slice(first_row, first_row + 1)).items() if not is_changed]
        self.assertEqual(unchanged, [], "first evaluated row")

    def test_detection(self):
        """the rows below the minimum range change no count of the detection-oriented evaluation, row 5 does"""
        setup(2)
        rng = np.random.default_rng(1)
        hr = np.abs(random_maps(rng))
        sr = hr * np.abs(1.0 + 0.3 * rng.standard_normal(hr.shape)).astype(np.float32)

        def result(rows, factor):
            evaluator = DetectionEvaluator(hr.shape[1:3])
            self.assertEqual(evaluator.first_row, 5)
            hr_changed, sr_changed = hr.copy(), sr.copy()
            hr_changed[:, rows] *= factor
            sr_changed[:, rows] *= factor
            evaluator.update(tf.constant(hr_changed), tf.constant(sr_changed))
            return evaluator.result()

        base = result(slice(0, 5), 1.0)
        self.assertEqual(result(slice(0, 5), 100.0), base)
        self.assertNotEqual(result(slice(5, 6), 100.0), base)


if __name__ == "__main__":
    unittest.main()
