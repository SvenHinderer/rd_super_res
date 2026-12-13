"""Tests of the classical bandwidth extrapolation (models/classical.py)."""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import crop, low_res_frames, low_res_maps, remove_mean, setup, targets

import numpy as np
import tensorflow as tf

from evaluation.evaluation import EvalLoop
from models.classical import L1Extrapolation, noise_level_gain
from utils.range_doppler import rD_processing

# noise-free targets on the grid of the high-res. map: (amplitudes, Doppler bins, range bins, phases); the
# targets at the range bins 60 and 61 are neighbors
ON_GRID = ([1.0, 0.5, 0.2], [10, -7, 20], [60, 61, 150], [0.3, 1.2, 2.0])


def relative_error(estimate, reference):
    return float(np.linalg.norm(estimate - reference) / np.linalg.norm(reference))


class TestRecordedSamples(unittest.TestCase):
    def test_recorded_samples_are_recovered_exactly(self):
        """
        The low-res. map is inverted to the recorded samples exactly (factor 2 and 4), also for chirps whose mean
        is not zero (the dropped DC bin is recovered from the zero-padded samples).
        """
        rng = np.random.default_rng(1)
        frames = rng.standard_normal((2, 64, 512)) + 0.3  # with a bias
        for factor in (2, 4):
            tr, info = setup(factor)
            model = L1Extrapolation(tr, info, iterations=1)
            maps = tf.constant(low_res_maps(frames, info)[..., 0], tf.complex64)
            self.assertLess(relative_error(model._recorded_samples(maps).numpy(), low_res_frames(frames, info)), 1e-5)
            # without the mean removal of the data pipeline
            lr = tf.constant(crop(frames, info), tf.float32)
            maps = tf.transpose(
                rD_processing(lr, whether_fftshift=True, zero_paddings=info["paddings_low_res"]), [2, 0, 1]
            )
            self.assertLess(relative_error(model._recorded_samples(maps).numpy(), crop(frames, info)), 1e-5)


class TestL1(unittest.TestCase):
    def setUp(self):
        self.tr, self.info = setup(2)
        self.model = L1Extrapolation(self.tr, self.info)

    def test_adjoint(self):
        """<A X, r> = Re <X, A^H r> under the real inner product"""
        rng = np.random.default_rng(0)
        shape = (1, 64, self.model.num_coefficients)
        X = tf.constant(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), tf.complex64)
        r = tf.constant(rng.standard_normal((1, 32, 256)), tf.float32)
        lhs = float(tf.reduce_sum(self.model._forward_op(X) * r))
        rhs = float(tf.reduce_sum(tf.math.real(tf.math.conj(X) * self.model._adjoint_op(r))))
        self.assertAlmostEqual(lhs / rhs, 1.0, delta=1e-4)

    def test_on_grid_targets(self):
        """noise-free targets on the grid of the high-res. map are extrapolated almost exactly"""
        frame = targets(*ON_GRID)[None]
        out = self.model.extrapolate(tf.constant(low_res_maps(frame, self.info)[..., 0], tf.complex64)).numpy()
        # the frames are compared after the removal of the mean of each chirp, as in the high-res. processing:
        # the mean of the low-res. chirps is removed over the recorded samples, the model extrapolates it as DC
        self.assertLess(relative_error(remove_mean(out), remove_mean(frame)), 0.01)

    def test_batch_sizes_in_eval_loop(self):
        """
        The evaluation calls the model inside a tf.function that is retraced with an unknown batch dimension
        when the batch size changes (e.g. the smaller last batch of the test set). The output of an example
        must not depend on the batch it is computed in (lambda is set for each example).
        """
        model = L1Extrapolation(self.tr, self.info, iterations=20)
        loop = EvalLoop(model, self.tr, loss_obj=None)
        rng = np.random.default_rng(2)
        frames = rng.standard_normal((3, 64, 512)) * np.array([1.0, 10.0, 0.1])[:, None, None]  # different levels
        maps = tf.constant(low_res_maps(frames, self.info), tf.complex64)
        full = loop.predict(maps).numpy()
        for batch in (2, 1):
            part = loop.predict(maps[:batch]).numpy()
            self.assertEqual(part.shape, (batch, *full.shape[1:]))
            np.testing.assert_allclose(part, full[:batch], rtol=1e-4, atol=1e-4)


class TestNoiseLevelGain(unittest.TestCase):
    def test_noise_level_of_a_completed_frame(self):
        """
        White noise in the recorded block only (a completed frame) lies 0.94 dB (factor 2) and 4.83 dB (factor 4)
        below white noise in the whole frame after the high-res. processing; noise_level_gain compensates it and
        equals the gains of the runs in experiments.py
        """
        import experiments

        rng = np.random.default_rng(0)
        noise = rng.standard_normal((40, 64, 512)).astype(np.float32)
        full = np.mean(np.abs(rD_processing(tf.constant(noise), whether_fftshift=True).numpy()) ** 2)
        for factor, level_db, run in ((2, -0.94, "l1_g1.114_s1"), (4, -4.83, "l1_x4_g1.743_s1")):
            _, info = setup(factor)
            (c_0, c_1), (s_0, s_1) = info["discarded_chirps"], info["discarded_samples"]
            block = np.zeros_like(noise)
            block[:, c_0 : 64 - c_1, s_0 : 512 - s_1] = noise[:, c_0 : 64 - c_1, s_0 : 512 - s_1]
            completed = np.mean(np.abs(rD_processing(tf.constant(block), whether_fftshift=True).numpy()) ** 2)
            self.assertAlmostEqual(10 * np.log10(completed / full), level_db, delta=0.1)
            gain = noise_level_gain(factor)
            self.assertAlmostEqual(20 * np.log10(gain), -level_db, delta=0.005)
            self.assertIn(f"baseline_gain = {gain:.3f}", experiments.RUNS[run])

    def test_gain_scales_the_output(self):
        """the gain multiplies the linear magnitudes of the output map"""
        tr, info = setup(4)
        frame = targets(*ON_GRID)[None]
        maps = tf.constant(low_res_maps(frame, info), tf.complex64)
        plain = tr.backward(L1Extrapolation(tr, info, iterations=5)(maps)).numpy()
        scaled = tr.backward(L1Extrapolation(tr, info, iterations=5, gain=1.743)(maps)).numpy()
        np.testing.assert_allclose(scaled, 1.743 * plain, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
