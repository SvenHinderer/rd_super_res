"""Tests of the resolution test with injected targets (evaluation/resolution.py)."""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import high_res_maps, low_res_maps, setup

import numpy as np

from evaluation.resolution import ResolutionEvaluator, resolve_pair
from utils.range_doppler import FIRST_RANGE_BIN


class TestCalibration(unittest.TestCase):
    def test_unit_peak_is_that_of_a_stationary_target_on_the_grid(self):
        """
        The amplitudes are calibrated with the peak of a stationary target in the center of a bin (a moving target
        is moved off the grid by the range-Doppler coupling and has a lower peak because of the range migration,
        see test_peak_of_moving_targets).
        """
        _, info = setup(2)
        evaluator = ResolutionEvaluator(info)
        for r in (30.0, 60.0, 120.0, 200.0):
            hr, _ = evaluator._target_maps(np.array([[r]]), np.array([[0.0]]), np.zeros((1, 1)))
            peak = float(np.abs(hr.numpy()).max())
            self.assertLess(abs(20 * np.log10(peak / evaluator._unit_peak)), 0.01, f"range {r} bins")

    def test_peak_of_moving_targets(self):
        """
        A moving target on the grid appears at its velocity bin and at its apparent range; its peak is lower
        than that of a stationary target only because of the range migration (smearing over the range bins).
        """
        _, info = setup(2)
        evaluator = ResolutionEvaluator(info)
        for velocity in (-27.0, -10.0, 10.0, 27.0):
            r = 80.0 - evaluator.coupling * velocity  # apparent range on the grid
            hr, _ = evaluator._target_maps(np.array([[r]]), np.array([[velocity]]), np.zeros((1, 1)))
            magnitude = np.abs(hr.numpy()[0, :, :, 0])
            i, j = np.unravel_index(np.argmax(magnitude), magnitude.shape)
            self.assertEqual((i, j - evaluator._doppler_zero), (80, int(velocity)))
            loss = -20 * np.log10(magnitude.max() / evaluator._unit_peak)
            self.assertGreaterEqual(loss, -0.01)
            self.assertLess(loss, 1.0, f"velocity {velocity} bins")


class TestCriterion(unittest.TestCase):
    def test_maxima_must_be_raised_by_the_targets(self):
        """
        Two maxima with a dip are resolved targets only if both are more than min_rise_db above the cut without
        the targets: a maximum that the noise already had does not count
        """
        cut = np.array([0.0, 0.0, 10.0, 0.0, 10.0, 0.0, 0.0])  # maxima at the bins 2 and 4
        without_targets = np.array([0.0, 0.0, 0.0, 0.0, 9.5, 0.0, 0.0])  # the maximum at bin 4 was already there
        self.assertTrue(resolve_pair(cut, 2.0, 4.0, 1.0, 3.0)[0])
        self.assertFalse(resolve_pair(cut, 2.0, 4.0, 1.0, 3.0, cut - without_targets, 1.0)[0])
        self.assertTrue(resolve_pair(cut, 2.0, 4.0, 1.0, 3.0, cut - without_targets, 0.0)[0])
        self.assertTrue(resolve_pair(cut, 2.0, 4.0, 1.0, 3.0, cut - np.zeros(7), 1.0)[0])

    def test_single_target_is_not_found_in_the_map_without_it(self):
        """a local maximum of the measured map at the position of the target is found only if the target raises it"""
        _, info = setup(2)
        evaluator = ResolutionEvaluator(info, min_rise_db=1.0)
        r, v = 100.0, 18.0
        measured = np.zeros((256, 64))
        measured[100, evaluator._doppler_zero + 18] = 6.0  # maximum of the noise
        with_target = measured.copy()
        with_target[100, evaluator._doppler_zero + 18] = 9.0
        self.assertIsNotNone(evaluator._analyze("single", measured, r, v, 0.0))  # without the condition
        self.assertIsNone(evaluator._analyze("single", measured, r, v, 0.0, measured))
        self.assertIsNotNone(evaluator._analyze("single", with_target, r, v, 0.0, measured))


class TestProcessing(unittest.TestCase):
    def test_target_maps_are_processed_like_recorded_frames(self):
        """
        The maps of the injected targets equal those of the data pipeline for the same frames (tests/helpers.py):
        high-res.: mean of each chirp removed; low-res.: truncated, then the mean of each chirp over the kept
        samples removed, zero-padded; the DC range bin is dropped in both
        """
        for factor in (2, 4):
            _, info = setup(factor)
            evaluator = ResolutionEvaluator(info)
            rng = np.random.default_rng(5)
            r, v, phases = rng.uniform(20, 200, (2, 2)), rng.uniform(-20, 20, (2, 2)), rng.uniform(0, 2 * np.pi, (2, 2))
            hr, lr = evaluator._target_maps(r, v, phases)
            signal = evaluator._target_signal(r, v, phases)
            for result, expected in ((hr.numpy(), high_res_maps(signal)), (lr.numpy(), low_res_maps(signal, info))):
                self.assertEqual(result.shape, expected.shape)
                self.assertLess(np.linalg.norm(result - expected) / np.linalg.norm(expected), 1e-5, f"factor {factor}")


class TestRangeMigration(unittest.TestCase):
    def test_range_changes_from_chirp_to_chirp(self):
        """
        The range of a moving target changes by v T_n per chirp: the peak of the range spectrum of each chirp
        moves linearly, symmetric about the center of the frame, where it lies at the apparent range (map row
        r: range bin r + FIRST_RANGE_BIN, the DC bin is dropped).
        """
        _, info = setup(2)
        evaluator = ResolutionEvaluator(info)
        r, v = 100.0, 27.0  # bins; 27 velocity bins = 4.7 m/s
        signal = evaluator._target_signal(np.array([[r]]), np.array([[v]]), np.zeros((1, 1)))[0]
        oversampling = 64
        window = np.hamming(signal.shape[1])
        spectra = np.abs(np.fft.rfft(signal * window, n=oversampling * signal.shape[1], axis=1))
        positions = np.argmax(spectra, axis=1) / oversampling - FIRST_RANGE_BIN  # rows of the hr map
        n = np.arange(signal.shape[0])
        slope, intercept = np.polyfit(n - (len(n) - 1) / 2, positions, 1)
        self.assertAlmostEqual(slope, evaluator.migration * v, delta=0.02 * evaluator.migration * v)
        self.assertAlmostEqual(intercept, r + evaluator.coupling * v, delta=0.02)
        # physical value: v dv T_n / dr per chirp
        dr, dv = evaluator.range_res, evaluator.velocity_res
        self.assertAlmostEqual(evaluator.migration, dv * 220e-6 / dr, delta=1e-9)
        self.assertGreater(slope * (len(n) - 1), 1.7)  # about 1.8 bins over the hr frame


if __name__ == "__main__":
    unittest.main()
