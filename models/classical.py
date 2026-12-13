"""
Classical (non-learned) super-resolution by bandwidth extrapolation with a sparse model: the l1 extrapolation.

The low-resolution frame contains the center 1 / sampling_rate of the fast-time samples and of the chirps of a
high-resolution frame with M chirps and N samples. The model recovers these recorded samples y from the
complex zero-padded low-resolution map (the phase is needed, see `complex_input`), extrapolates the missing
samples with 2D complex exponentials on the frequency grid of the high-resolution map, keeps the recorded
samples (data consistency), and processes the completed frame like a high-resolution frame (mean of each chirp,
Hamming windows, FFTs, see utils/datasets_creator.py and utils/range_doppler.py). The output is the
transformed high-resolution map, as for the learned models.

The frame (chirp m, fast-time sample n) is modeled as

    x(m, n) = Re( sum_{l, k} X[l, k] exp(j 2 pi (l m / M + k n / N)) ),   k = 0 ... N/2 (non-negative range frequencies)

and X is the l1-regularized least-squares (LASSO) estimate

    min_X  || A X - y ||^2 + lambda || X ||_1,     A X = crop(x(X)),     lambda = alpha lambda_max,

with || X ||_1 = the sum of the magnitudes of the complex coefficients, in the form of Beck & Teboulle (SIAM J.
Imaging Sci. 2(1), 2009), problem (1.3), computed with their FISTA (eqs. (4.1)-(4.3)). lambda_max = 2 max |A^H y|:
for lambda >= lambda_max the solution is X = 0 (Kim et al., IEEE JSTSP 1(4), 2007). A is a 2D inverse FFT
(real part, cropped to the recorded samples), its adjoint a 2D FFT of the zero-padded samples.

The model assumes targets on the grid of the high-resolution map; targets between the grid points are
extrapolated with larger errors (basis mismatch).
"""

import gin
import numpy as np
import tensorflow as tf

from utils.data_transform import DataTransformer
from utils.range_doppler import FIRST_RANGE_BIN, rD_processing


def noise_level_gain(factor, num_samples=512, num_chirps=64):
    """
    Gain that brings the noise of a completed frame to the level of a high-resolution map. Only the recorded
    block (the center 1 / factor of the samples and of the chirps) of a completed frame carries noise, the
    extrapolated samples carry the extrapolated targets. After the Hamming windows of the high-resolution
    processing, white noise of the block has sum(w^2 over the block) / sum(w^2 over the frame) of the power of
    white noise in the whole frame: -0.94 dB for factor 2 (gain 1.114) and -4.83 dB for factor 4 (gain 1.743).
    The peaks of extrapolated targets already have the level of the high-resolution map.
    """
    power = 1.0
    for size in (num_samples, num_chirps):
        window = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(size) / size)) ** 2  # tf.signal.hamming_window
        kept, first = size // factor, (size - size // factor) // 2
        power *= window.sum() / window[first : first + kept].sum()
    return float(np.sqrt(power))


def _fft_flops(size):
    """operations of a complex FFT of length `size`"""
    return 5 * size * np.log2(size)


@gin.configurable
class L1Extrapolation(tf.keras.Model):
    """Bandwidth extrapolation of the low-resolution frame with the l1-regularized sparse model of this module."""

    complex_input = True  # the Evaluator passes the complex low-resolution map

    def __init__(self, data_transformer: DataTransformer, dataset_info, alpha=0.003, iterations=300, gain=1.0):
        """
        Args:
            data_transformer: DataTransformer of the data pipeline (for the output representation)
            dataset_info: metadata of the dataset as returned by DatasetLoader.load_datasets (number of
                samples and chirps, zero-padding of the low-resolution frames)
            alpha: lambda relative to lambda_max = 2 max |A^H y| of each example
            iterations: number of FISTA iterations
            gain: factor on the linear magnitudes of the output map, see noise_level_gain
        """
        super().__init__(name="L1")
        self.gain = float(gain)
        pad = dataset_info["paddings_low_res"]
        if pad is None or not any(pad["samples"]):
            raise ValueError("The 'L1' model needs the zero-padded low-resolution map (zero_padding = True).")
        self.data_transformer = data_transformer
        self.num_samples, self.num_chirps = int(dataset_info["num_samples"]), int(dataset_info["num_chirps"])
        self.pad = {key: [int(v) for v in value] for key, value in pad.items()}
        self.s0, self.c0 = self.pad["samples"][0], self.pad["chirps"][0]  # first recorded sample and chirp
        self.ns = self.num_samples - sum(self.pad["samples"])  # recorded samples per chirp
        self.nc = self.num_chirps - sum(self.pad["chirps"])  # recorded chirps
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.num_coefficients = self.num_samples // 2 + 1  # range frequencies 0 ... N/2
        self.lipschitz = self._lipschitz_constant()

    def _paddings(self):
        """paddings of tf.pad from the recorded block (chirps, samples) to the high-resolution frame"""
        return [self.pad["chirps"], self.pad["samples"]]

    def _keep_recorded(self, x, y):
        """data consistency: the recorded samples of the completed frame x (B, chirps, samples) are replaced by y"""
        mask = tf.pad(tf.ones([self.nc, self.ns]), self._paddings())
        return mask * tf.pad(y, [[0, 0], *self._paddings()]) + (1.0 - mask) * x

    def _recorded_samples(self, low_res_map):
        """
        Inverts rD_processing with zero-padding: complex low-resolution map (B, range bins, Doppler bins) ->
        recorded real samples (B, recorded chirps, recorded samples). The dropped DC range bin adds the same
        value to all samples of a chirp; it is recovered from the zero-padded samples, which must be zero.
        """
        x = tf.signal.ifftshift(low_res_map, axes=2)
        x = tf.signal.ifft(x)[:, :, self.c0 : self.c0 + self.nc]
        x = x / tf.cast(tf.signal.hamming_window(self.nc), tf.complex64)
        x = tf.transpose(x, [0, 2, 1])  # (B, recorded chirps, range bins 1 ... N/2)
        x = tf.concat([tf.zeros_like(x[..., :FIRST_RANGE_BIN]), x], axis=-1)  # DC bin, unknown
        x = tf.signal.irfft(x, fft_length=[self.num_samples])  # windowed chirps without their DC component
        outside = 1.0 - tf.pad(tf.ones([self.ns]), [self.pad["samples"]])  # zero-padded samples
        x = x - tf.reduce_sum(x * outside, axis=-1, keepdims=True) / tf.reduce_sum(outside)
        return x[..., self.s0 : self.s0 + self.ns] / tf.signal.hamming_window(self.ns)

    def _synthesize(self, X):
        """coefficients (B, chirps, range frequencies 0 ... N/2) -> real frame x(X) (B, chirps, samples)"""
        X_full = tf.concat([X, tf.zeros_like(X[..., : self.num_samples - self.num_coefficients])], axis=-1)
        return tf.math.real(tf.signal.ifft2d(X_full)) * float(self.num_samples * self.num_chirps)

    def _forward_op(self, X):
        """A X = crop(x(X)): the recorded samples (B, recorded chirps, recorded samples)"""
        return self._synthesize(X)[:, self.c0 : self.c0 + self.nc, self.s0 : self.s0 + self.ns]

    def _adjoint_op(self, r):
        """A^H r under the real inner product Re <X, Z>"""
        full = tf.pad(r, [[0, 0], *self._paddings()])
        return tf.signal.fft2d(tf.cast(full, tf.complex64))[..., : self.num_coefficients]

    def _lipschitz_constant(self):
        """
        Lipschitz constant L = 2 lambda_max(A^H A) of the gradient 2 A^H (A X - y) of the data term || A X - y ||^2
        (Beck & Teboulle 2009, Example 2.2). Largest eigenvalue of A^H A by power iteration, plus 1 %.
        """
        rng = np.random.default_rng(0)
        shape = (1, self.num_chirps, self.num_coefficients)
        v = tf.constant(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), tf.complex64)
        for _ in range(50):
            v = self._adjoint_op(self._forward_op(v))
            v = v / tf.cast(tf.norm(v), tf.complex64)
        return 2.0 * 1.01 * float(tf.abs(tf.norm(self._adjoint_op(self._forward_op(v)))))

    @tf.function(reduce_retracing=True)
    def extrapolate(self, low_res_map):
        """complex low-resolution map (B, range bins, Doppler bins) -> completed real frame (B, chirps, samples)"""
        y = self._recorded_samples(low_res_map)
        ATy = self._adjoint_op(y)
        # lambda = alpha lambda_max with lambda_max = 2 max |A^H y|; threshold of the shrinkage: lambda / L
        tau = self.alpha * 2.0 * tf.reduce_max(tf.abs(ATy), axis=[1, 2], keepdims=True) / self.lipschitz
        # FISTA with constant step size 1 / L (Beck & Teboulle 2009, eqs. (4.1)-(4.3)), starting from X = 0
        X = tf.zeros_like(ATy)
        Z = X
        t = tf.constant(1.0)
        for _ in tf.range(self.iterations):
            # (4.1), X = p_L(Z): step 1 / L along the gradient 2 A^H (A Z - y), then shrinkage (eq. (1.5)) of the
            # magnitudes of the complex coefficients by lambda / L
            V = Z - 2.0 * self._adjoint_op(self._forward_op(Z) - y) / self.lipschitz
            magnitude = tf.abs(V)
            X_new = V * tf.cast(tf.maximum(0.0, 1.0 - tau / tf.maximum(magnitude, 1e-30)), tf.complex64)
            t_new = (1.0 + tf.sqrt(1.0 + 4.0 * t * t)) / 2.0  # (4.2)
            Z = X_new + tf.cast((t - 1.0) / t_new, tf.complex64) * (X_new - X)  # (4.3)
            X, t = X_new, t_new
        return self._keep_recorded(self._synthesize(X), y)

    def call(self, low_res_cplx, training=False):
        """complex low-resolution maps (B, range bins, Doppler bins, frames) -> transformed high-resolution
        map (B, range bins, Doppler bins, channels). Only the most recent frame is used."""
        low_res_cplx = tf.cast(low_res_cplx, tf.complex64)
        frame = self.extrapolate(low_res_cplx[..., -1])
        # like a high-resolution frame: mean of each chirp over all samples (the low-resolution frames have zero
        # mean over the recorded samples only, see DatasetCreator)
        frame = frame - tf.reduce_mean(frame, axis=-1, keepdims=True)
        high_res = tf.transpose(rD_processing(frame, whether_fftshift=True), [2, 0, 1])
        return self.data_transformer.forward(tf.cast(self.gain, tf.complex64) * high_res[..., None])

    def flops_per_example(self):
        """
        Floating-point operations of one example, counted analytically (the TensorFlow profiler does not count
        FFTs; complex FFT of length n: 5 n log2 n). Per FISTA iteration: A and A^H (one 2D FFT each) and about
        20 operations per coefficient for the gradient step, the soft thresholding and the momentum.
        """
        fft2 = _fft_flops(self.num_samples * self.num_chirps)
        per_iteration = 2 * fft2 + 20 * self.num_chirps * self.num_coefficients
        # inversion of the low-resolution map, A^H y, synthesis and range-Doppler processing (about 4 FFTs)
        return int(self.iterations * per_iteration + 4 * fft2)
