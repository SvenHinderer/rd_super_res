"""
Tests of the signal model of the resolution test (evaluation/resolution.py) in physical units: a point target
at the range r and with the radial velocity v, injected with a requested SNR.

Radar parameters (configs/config.gin, configs/eval.gin): chirp from f_0 = 59 GHz to 63 GHz (B = 4 GHz, center
frequency f_c = 61 GHz), N = 512 samples per chirp at 2.56 MHz (T_chirp = N T_m = 200 us), M = 64 chirps with the
repetition time T_n = 220 us. Bin widths of the high-res. map: dr = c / (2 B) = 3.75 cm, dv = c / (2 f_c M T_n) =
0.175 m/s. Row i of a map is the range (i + 1) dr (the DC bin is dropped), column j the velocity (j - M / 2) dv.

Already tested in test_resolution.py: the calibration of the amplitude (peak of a stationary target in the center
of a bin), the processing of the injected targets like recorded frames, and the range migration from chirp to
chirp.
"""

import os
import sys
import unittest
from unittest import mock

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import high_res_maps, low_res_maps, setup

import numpy as np
import tensorflow as tf

from evaluation.resolution import ResolutionEvaluator
from utils.range_doppler import FIRST_RANGE_BIN

C = 299792458.0  # speed of light in m/s
F_0, BANDWIDTH = 59e9, 4e9  # start frequency and bandwidth of the chirp in Hz
F_C = F_0 + BANDWIDTH / 2  # center frequency
N, M = 512, 64  # samples per chirp, chirps
T_M = 1 / 2.56e6  # sampling interval in s
T_N = 220e-6  # chirp repetition time in s
T_CHIRP = N * T_M
DR = C / (2 * BANDWIDTH)  # range bin in m
DV = C / (2 * F_C * M * T_N)  # velocity bin in m/s

# targets (range in m, velocity in m/s, phase): slow and fast, both directions, not on the grid of the bins
TARGETS = [(3.2, 1.3, 0.3), (5.07, -4.5, 1.0), (1.513, 4.6, 2.0), (7.9, -0.4, 4.0), (2.0, 0.0, 0.0), (8.611, 2.9, 5.5)]


def signal_of_the_docstring(r, v, phi):
    """
    Frame (chirps n, samples m) of one target with amplitude 1, as in the docstring of evaluation/resolution.py:

        x(m, n) = cos(-2 pi (2 B r(n) / (T_chirp c) T_m m + 2 f_0 v / c (T_m m + T_n n)) + phi),
        r(n) = r + v (n - (M - 1) / 2) T_n
    """
    m = np.arange(N)[None, :]  # fast time
    n = np.arange(M)[:, None]  # slow time
    r_n = r + v * (n - (M - 1) / 2) * T_N
    cycles = 2 * BANDWIDTH * r_n / (T_CHIRP * C) * T_M * m + 2 * F_0 * v / C * (T_M * m + T_N * n)
    return np.cos(-2 * np.pi * cycles + phi)


def in_bins(r, v, phi):
    """arguments of ResolutionEvaluator._target_signal and _target_maps for one target: map row, velocity bin, phase"""
    return np.array([[r / DR - FIRST_RANGE_BIN]]), np.array([[v / DV]]), np.array([[phi]])


def peak_position(values):
    """sub-bin position of the maximum of a 1D array (vertex of the parabola through the maximum and its neighbors)"""
    k = int(np.argmax(values))
    left, center, right = values[k - 1], values[k], values[k + 1]
    return k + 0.5 * (left - right) / (left - 2 * center + right)


class TestSignal(unittest.TestCase):
    def test_signal_is_the_formula_of_the_docstring(self):
        """
        _target_signal works in bins (map row r / dr - 1, velocity v / dv). It gives the signal of the docstring,
        which is written with the physical parameters, for every target; the bin widths and the range-Doppler
        coupling of the evaluator are dr = c / (2 B), dv = c / (2 f_c M T_n) and f_0 T_chirp / B = 2.95 mm per m/s.
        """
        _, info = setup(2)
        evaluator = ResolutionEvaluator(info)
        self.assertAlmostEqual(evaluator.range_res, DR, delta=1e-12)
        self.assertAlmostEqual(evaluator.velocity_res, DV, delta=1e-12)
        self.assertAlmostEqual(evaluator.coupling * DR / DV, F_0 * T_CHIRP / BANDWIDTH, delta=1e-12)
        self.assertAlmostEqual(F_0 * T_CHIRP / BANDWIDTH, 2.95e-3, delta=1e-12)
        for r, v, phi in TARGETS:
            signal = evaluator._target_signal(*in_bins(r, v, phi))[0]
            np.testing.assert_allclose(signal, signal_of_the_docstring(r, v, phi), atol=1e-9, err_msg=f"{r} m, {v} m/s")


class TestPosition(unittest.TestCase):
    def test_peak_at_the_predicted_bin_in_both_maps(self):
        """
        A target at the range r with the velocity v appears in the high-res. map and in the zero-padded low-res.
        map (factor 2 and 4) at

            row     (r + f_0 v T_chirp / B) / dr - 1     apparent range: range-Doppler coupling
            column  v / dv + M / 2                       velocity on the axis of the center frequency f_c

        within 0.03 bins (sub-bin position of the maximum, parabola through 3 bins in dB). The column needs the
        range migration: the carrier term 2 f_0 v / c alone gives f_0 / f_c of the velocity, 0.86 bins less at
        4.6 m/s. The coupling shifts the fastest targets by 0.36 range bins.
        """
        for factor in (2, 4):
            _, info = setup(factor)
            evaluator = ResolutionEvaluator(info)
            for r, v, phi in TARGETS:
                row = (r + F_0 * v * T_CHIRP / BANDWIDTH) / DR - FIRST_RANGE_BIN
                column = v / DV + M // 2
                high_res, low_res = evaluator._target_maps(*in_bins(r, v, phi))
                for name, complex_map in (("high-res.", high_res), ("low-res.", low_res)):
                    magnitude_db = 20 * np.log10(np.abs(complex_map.numpy()[0, :, :, 0]) + 1e-12)
                    i, j = np.unravel_index(np.argmax(magnitude_db), magnitude_db.shape)
                    message = f"factor {factor}, {name} map, target {r} m, {v} m/s"
                    self.assertAlmostEqual(peak_position(magnitude_db[:, j]), row, delta=0.03, msg=message)
                    self.assertAlmostEqual(peak_position(magnitude_db[i, :]), column, delta=0.03, msg=message)
        # size of the two effects for the target at 1.513 m with 4.6 m/s
        self.assertAlmostEqual(F_0 * 4.6 * T_CHIRP / BANDWIDTH / DR, 0.36, delta=0.01)  # coupling in range bins
        self.assertAlmostEqual((1 - F_0 / F_C) * 4.6 / DV, 0.86, delta=0.01)  # migration in velocity bins


class TestSnr(unittest.TestCase):
    def test_requested_snr_is_realized(self):
        """
        The amplitude of an injected target is A = sqrt(SNR * noise) / (peak of a target with amplitude 1), where
        noise is the median CA-CFAR noise estimate of the range bin of the target at least 16 Doppler bins from
        zero velocity (ResolutionEvaluator.evaluate).

        Here the 'measured' high-res. map has the same power sigma^2 in all bins (random phases), so that every
        noise estimate is sigma^2, and the target is stationary and in the center of a bin (the random positions
        of the evaluator are replaced). The bin of the target is empty in the measured map, so that its magnitude
        is that of the target alone: the peak power is SNR * sigma^2, for each requested SNR.

        The 'measured' low-res. map is empty: its peak is that of the target, lower by 40 log10(f) dB (the sums of
        the Hamming windows over 1 / f of the samples and 1 / f of the chirps).
        """
        sigma, row, column = 3.0, 100, M // 2  # column of zero velocity
        snr_levels_db = (10.0, 20.0, 30.0)
        rng = np.random.default_rng(4)
        measured_high_res = sigma * np.exp(2j * np.pi * rng.uniform(size=(1, N // 2, M, 1)))
        measured_high_res[0, row, column, 0] = 0.0
        measured_low_res = np.zeros_like(measured_high_res)
        dataset = [(tf.constant(measured_low_res, tf.complex64), tf.constant(measured_high_res, tf.complex64), None)]

        for factor in (2, 4):
            transformer, info = setup(factor)

            class IdentityLoop:
                """stands for the EvalLoop of a model that returns the low-res. map"""

                data_transformer = transformer

                def predict(self, low_res_cplx):
                    return transformer.forward(low_res_cplx)

            evaluator = ResolutionEvaluator(
                info, num_maps=1, snr_levels_db=snr_levels_db, separations=(1.0,), num_example_maps=1
            )
            stationary_on_grid = (np.array([float(row)]), np.array([0.0]))  # map row and velocity bin of the target
            with mock.patch.object(evaluator, "_positions", return_value=stationary_on_grid):
                result = evaluator.evaluate(IdentityLoop(), dataset, num_examples=1)

            # result["examples"]: the maps (dB) around the target, for each SNR and each method
            examples = result["examples"]
            for snr_db in snr_levels_db:
                peak_db = {}
                for method in ("high_res", "low_res"):
                    select = (examples["kind"] == "single") & (examples["method"] == method)
                    select = select & (examples["snr_db"] == snr_db)
                    saved_map, origin = examples["maps"][select][0], examples["origin"][select][0]
                    peak_db[method] = saved_map[row - origin[0], column - origin[1]]
                    self.assertAlmostEqual(peak_db[method], saved_map.max(), delta=1e-4)  # it is the maximum
                message = f"factor {factor}, SNR {snr_db} dB"
                realized_snr_db = peak_db["high_res"] - 20 * np.log10(sigma)
                self.assertAlmostEqual(realized_snr_db, snr_db, delta=0.01, msg=message)
                peak_loss_db = peak_db["high_res"] - peak_db["low_res"]
                self.assertAlmostEqual(peak_loss_db, 40 * np.log10(factor), delta=0.01, msg=message)
            self.assertAlmostEqual(result["snr_loss_low_res_db"], 20 * np.log10(factor), delta=1e-9)

    def test_low_res_snr_is_lower_by_20_log10_f(self):
        """
        SNR = (peak power of a stationary target in the center of a bin) / (mean power of white noise), both
        processed like recorded frames. In the low-res. map, the peak power is lower by f^4 (see above) and the
        noise power by f^2 (1 / f of the samples and of the chirps): the SNR is lower by f^2, i.e. by 20 log10(f)
        dB = 6 dB for factor 2 and 12 dB for factor 4 ('snr_loss_low_res_db' of the results). The noise power is
        estimated from 8 frames of white noise, tolerance 0.3 dB.
        """
        rng = np.random.default_rng(3)
        noise_frames = rng.standard_normal((8, M, N))
        for factor in (2, 4):
            _, info = setup(factor)
            evaluator = ResolutionEvaluator(info)
            target_high_res, target_low_res = evaluator._target_maps(
                np.array([[100.0]]), np.zeros((1, 1)), np.zeros((1, 1))
            )
            peak_power_high_res = np.abs(target_high_res.numpy()).max() ** 2
            peak_power_low_res = np.abs(target_low_res.numpy()).max() ** 2
            noise_power_high_res = np.mean(np.abs(high_res_maps(noise_frames)) ** 2)
            noise_power_low_res = np.mean(np.abs(low_res_maps(noise_frames, info)) ** 2)

            snr_high_res_db = 10 * np.log10(peak_power_high_res / noise_power_high_res)
            snr_low_res_db = 10 * np.log10(peak_power_low_res / noise_power_low_res)
            expected_db = 20 * np.log10(factor)
            self.assertAlmostEqual(snr_high_res_db - snr_low_res_db, expected_db, delta=0.3, msg=f"factor {factor}")
            # the two parts
            self.assertAlmostEqual(10 * np.log10(peak_power_high_res / peak_power_low_res), 2 * expected_db, delta=0.01)
            self.assertAlmostEqual(10 * np.log10(noise_power_high_res / noise_power_low_res), expected_db, delta=0.3)


if __name__ == "__main__":
    unittest.main()
