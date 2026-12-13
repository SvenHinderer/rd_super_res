"""
Tests of the l1 extrapolation (models/classical.py, L1Extrapolation) on a small frame, against a dense NumPy
solution of the same problem.

The model describes a frame of M chirps and N samples by complex coefficients X[l, k],

    x(m, n) = Re( sum_{l, k} X[l, k] exp(j 2 pi (l m / M + k n / N)) ),    l = 0 ... M - 1,  k = 0 ... N / 2,

and estimates them from the recorded samples y (the center chirps and samples) as the minimizer of

    F(X) = || Re(E X) - y ||^2 + lambda || X ||_1,     lambda = alpha lambda_max,  lambda_max = 2 max |E^H y|

(LASSO in the form of Beck & Teboulle 2009, problem (1.3)), where the matrix E (recorded samples x coefficients)
contains the complex exponentials at the recorded samples. A X = Re(E X) is the forward operator of the model,
and A^H r = E^H r its adjoint under the real inner product (<A X, r> = Re <X, A^H r> is tested in
test_classical.py, TestL1.test_adjoint).

Here: M = 8 chirps and N = 32 samples, of which 4 chirps and 16 samples are recorded (factor 2), i.e. 64 recorded
samples and 8 * 17 = 136 coefficients.
"""

import os
import sys
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import low_res_frames, low_res_maps, setup

import numpy as np
import tensorflow as tf

from models.classical import L1Extrapolation

M, N = 8, 32  # chirps and samples of the small high-res. frame
INFO = {
    "num_samples": N,
    "num_chirps": M,
    "discarded_samples": [8, 8],
    "discarded_chirps": [2, 2],
    "paddings_low_res": {"samples": [8, 8], "chirps": [2, 2]},
}
RECORDED_CHIRPS, RECORDED_SAMPLES = np.arange(2, 6), np.arange(8, 24)
ALPHA, ITERATIONS = 0.05, 300  # 300 FISTA iterations as in configs/config.gin


def small_frame():
    """high-res. frame (M, N): two targets on the grid of the range-Doppler map and noise"""
    rng = np.random.default_rng(0)
    m, n = np.arange(M)[:, None], np.arange(N)[None, :]
    frame = np.cos(2 * np.pi * (2 * m / M + 5 * n / N) + 0.4) + 0.6 * np.cos(
        2 * np.pi * (-1 * m / M + 11 * n / N) + 2.0
    )
    return frame + 0.1 * rng.standard_normal((M, N))


def exponentials(chirps, samples):
    """
    Matrix with the entries exp(j 2 pi (l m / M + k n / N)). Rows: the positions (m, n) of the frame with m in
    `chirps` and n in `samples`; columns: the coefficients (l, k) with l = 0 ... M - 1 and k = 0 ... N / 2 (both
    in the order of numpy.ravel, i.e. the last index runs fastest).
    """
    m, n = np.meshgrid(chirps, samples, indexing="ij")  # positions
    l_grid, k_grid = np.meshgrid(np.arange(M), np.arange(N // 2 + 1), indexing="ij")  # frequencies
    return np.exp(2j * np.pi * (np.outer(m.ravel(), l_grid.ravel()) / M + np.outer(n.ravel(), k_grid.ravel()) / N))


def dense_matrix(model):
    """
    The matrix E with A X = Re(E X), column by column from the forward operator of the model: the coefficient
    X[l, k] = 1 (all others zero) gives the real part of its column, X[l, k] = j gives Re(j E) = -Im(E).
    """
    shape = (model.num_chirps, model.num_coefficients)
    E = np.zeros((model.nc * model.ns, shape[0] * shape[1]), dtype=complex)
    for column in range(E.shape[1]):
        X = np.zeros(shape, dtype=np.complex64)
        X.flat[column] = 1.0
        real_part = model._forward_op(tf.constant(X[None])).numpy().ravel()
        X.flat[column] = 1.0j
        imaginary_part = -model._forward_op(tf.constant(X[None])).numpy().ravel()
        E[:, column] = real_part + 1j * imaginary_part
    return E


# A X and A^H r with numpy.einsum (written-out sums) instead of E @ X: the matrix products of the BLAS library
# start threads, which makes the 1000 iterations of the reference below very slow on a busy machine.
def forward(E, X):
    """A X = Re(E X) = Re(sum_c E[p, c] X[c])"""
    return np.real(np.einsum("pc,c->p", E, X))


def adjoint(E, r):
    """A^H r = E^H r = sum_p conj(E[p, c]) r[p]"""
    return np.einsum("pc,p->c", E.conj(), r)


def objective(E, y, lam, X):
    """F(X) = || Re(E X) - y ||^2 + lambda || X ||_1"""
    return np.sum((forward(E, X) - y) ** 2) + lam * np.sum(np.abs(X))


def lasso_ista(E, y, lam, iterations=1000):
    """
    Reference solution of the LASSO problem in float64 with ISTA (iterative soft thresholding, the method that
    FISTA accelerates; Beck & Teboulle 2009, eq. (1.4) with the step size t = 1 / L), starting from X = 0:

        V = X - 2 t A^H (A X - y)                  gradient step of the data term || A X - y ||^2
        X = V max(0, 1 - lambda t / |V|)           soft thresholding of the magnitudes, eq. (1.5)

    with L = 2 x the largest eigenvalue of A^H A. For the frame of this file, X changes by less than 1e-14
    (relative) per iteration after 630 iterations.
    """
    L = 2.0 * np.linalg.eigvalsh(np.real(E @ E.conj().T)).max()  # A A^H has the nonzero eigenvalues of A^H A
    X = np.zeros(E.shape[1], dtype=complex)
    for _ in range(iterations):
        V = X - 2.0 * adjoint(E, forward(E, X) - y) / L
        X = V * np.maximum(0.0, 1.0 - (lam / L) / np.maximum(np.abs(V), 1e-300))
    return X


class L1WithCoefficients(L1Extrapolation):
    """
    L1Extrapolation that keeps the coefficients X. (extrapolate returns only the completed frame. Its last call of
    _synthesize is the one for the result of FISTA, so `coefficients` then contains this result.)
    """

    def _synthesize(self, X):
        self.coefficients = X
        return super()._synthesize(X)


class TestLasso(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        transformer, _ = setup(2)
        cls.transformer = transformer
        cls.model = L1WithCoefficients(transformer, INFO, alpha=ALPHA, iterations=ITERATIONS)
        frame = small_frame()[None]
        cls.low_res_map = tf.constant(low_res_maps(frame, INFO)[..., 0], tf.complex64)
        cls.y = low_res_frames(frame, INFO)[0].ravel()  # the 64 recorded samples
        cls.E = dense_matrix(cls.model)
        cls.lam = ALPHA * 2.0 * np.abs(adjoint(cls.E, cls.y)).max()  # alpha lambda_max
        # Without tf.function, so that the coefficients are values.
        tf.config.run_functions_eagerly(True)
        try:
            cls.completed_frame = cls.model.extrapolate(cls.low_res_map).numpy()[0]
        finally:
            tf.config.run_functions_eagerly(False)
        cls.X = cls.model.coefficients.numpy()[0].ravel().astype(complex)

    def test_matrix_of_the_forward_operator(self):
        """
        The forward operator of the model is A X = Re(E X) with E[(m, n), (l, k)] = exp(j 2 pi (l m / M + k n / N))
        at the recorded chirps m = 2 ... 5 and samples n = 8 ... 23 (formula of the docstring of models/classical.py).
        """
        self.assertEqual((self.model.nc, self.model.ns), (4, 16))
        self.assertEqual((self.model.c0, self.model.s0), (2, 8))
        self.assertEqual(self.E.shape, (64, 136))
        np.testing.assert_allclose(self.E, exponentials(RECORDED_CHIRPS, RECORDED_SAMPLES), atol=1e-5)

    def test_step_size(self):
        """
        FISTA with the constant step size 1 / L needs L >= 2 x the largest eigenvalue of A^H A, the Lipschitz
        constant of the gradient 2 A^H (A X - y) of the data term || A X - y ||^2 (Beck & Teboulle 2009, Example
        2.2 and Sec. 4). The model uses 1.01 times this value (power iteration, + 1 %).

        A^H A (136 complex coefficients = 272 real numbers) has the same nonzero eigenvalues as the 64 x 64 matrix
        A A^H = Re(E E^H). Its entries are M (N / 2 + 1) on the diagonal, M for two samples of the same chirp
        with an even distance, and 0 otherwise. The largest eigenvalue is therefore M (N + n_s) / 2 for n_s
        recorded samples per chirp, with the eigenvectors: one chirp constant or alternating (range frequency
        0 or N / 2). All other eigenvalues are M N / 2.
        """
        eigenvalues = np.linalg.eigvalsh(np.real(self.E @ self.E.conj().T))
        largest = eigenvalues.max()
        self.assertAlmostEqual(largest, M * (N + 16) / 2, delta=1e-3)  # 192
        self.assertAlmostEqual(eigenvalues.min(), M * N / 2, delta=1e-3)  # 128
        self.assertAlmostEqual(self.model.lipschitz / (2 * largest), 1.01, delta=1e-4)
        # frames of the dataset: 64 chirps, 512 samples, of which 256 (factor 2) or 128 (factor 4) are recorded
        for factor in (2, 4):
            model = L1Extrapolation(*setup(factor))
            largest = 64 * (512 + 512 // factor) / 2
            self.assertAlmostEqual(model.lipschitz / (2 * largest), 1.01, delta=1e-4, msg=f"factor {factor}")

    def test_first_iteration(self):
        """
        One FISTA iteration from X = 0 is the ISTA step of Beck & Teboulle 2009, eq. (1.4), with t = 1 / L:

            X = T_{lambda / L}(2 A^H y / L),     L = 1.01 x 2 x the largest eigenvalue of A^H A,

        computed here with the dense matrix. This checks the factors 2 of the gradient and of L in the iteration
        itself; the other tests check the solution it converges to, which does not depend on the step size.
        """
        model = L1WithCoefficients(self.transformer, INFO, alpha=ALPHA, iterations=1)
        tf.config.run_functions_eagerly(True)
        try:
            model.extrapolate(self.low_res_map)
        finally:
            tf.config.run_functions_eagerly(False)
        X = model.coefficients.numpy()[0].ravel().astype(complex)
        L = 1.01 * 2.0 * np.linalg.eigvalsh(np.real(self.E @ self.E.conj().T)).max()
        V = 2.0 * adjoint(self.E, self.y) / L
        expected = V * np.maximum(0.0, 1.0 - (self.lam / L) / np.maximum(np.abs(V), 1e-300))
        self.assertGreater(np.count_nonzero(expected), 2)
        np.testing.assert_allclose(X, expected, rtol=0, atol=1e-4 * np.abs(expected).max())

    def test_fista_gives_the_lasso_solution(self):
        """
        The coefficients after 300 FISTA iterations of the model equal the reference solution (ISTA in float64 with
        the dense matrix, run to convergence): same coefficients, same value of the objective F, and the
        completed frame is x(X) of the reference outside the recorded samples and y at the recorded samples.
        """
        X_reference = lasso_ista(self.E, self.y, self.lam)
        self.assertLess(np.abs(self.X - X_reference).max(), 1e-5 * np.abs(X_reference).max())
        F, F_reference = objective(self.E, self.y, self.lam, self.X), objective(self.E, self.y, self.lam, X_reference)
        self.assertAlmostEqual(F / F_reference, 1.0, delta=1e-6)
        # sparse solution: the two targets and a few noise coefficients (9 of 136 are not zero)
        self.assertLess(np.count_nonzero(X_reference), 20)

        frame_reference = np.real(exponentials(np.arange(M), np.arange(N)) @ X_reference).reshape(M, N)
        recorded = np.zeros((M, N), dtype=bool)
        recorded[2:6, 8:24] = True
        np.testing.assert_allclose(self.completed_frame[~recorded], frame_reference[~recorded], atol=1e-5)
        np.testing.assert_allclose(self.completed_frame[recorded], self.y, atol=1e-5)  # data consistency

    def test_optimality_conditions(self):
        """
        X minimizes F if and only if the negative gradient of the data term || A X - y ||^2,
        g = 2 A^H (y - A X) = 2 E^H (y - Re(E X)), fulfills (KKT conditions of the LASSO, e.g. Kim et al. 2007):

            |g[c]| <= lambda                  for all coefficients c
            g[c] = lambda X[c] / |X[c]|       for the coefficients X[c] that are not zero
        """
        g = 2.0 * adjoint(self.E, self.y - forward(self.E, self.X))
        self.assertLess(np.abs(g).max(), self.lam * (1 + 1e-4))
        nonzero = np.abs(self.X) > 1e-3 * np.abs(self.X).max()
        self.assertGreaterEqual(np.count_nonzero(nonzero), 2)  # at least the two targets
        direction = self.X[nonzero] / np.abs(self.X[nonzero])
        self.assertLess(np.abs(g[nonzero] - self.lam * direction).max(), 1e-4 * self.lam)

    def test_zero_solution_for_alpha_of_at_least_one(self):
        """
        For lambda >= lambda_max = 2 max |A^H y|, i.e. alpha >= 1, the solution is X = 0 (it fulfills the optimality
        conditions: g = 2 A^H y, |g| <= lambda): nothing is extrapolated, the completed frame is the recorded
        block y surrounded by zeros. For alpha a little below 1, the strongest coefficient is not zero.
        """
        recorded = np.zeros((M, N), dtype=bool)
        recorded[2:6, 8:24] = True
        largest_sample = np.abs(self.y).max()
        for alpha in (1.0, 2.0):
            model = L1Extrapolation(self.transformer, INFO, alpha=alpha, iterations=20)
            frame = model.extrapolate(self.low_res_map).numpy()[0]
            self.assertLess(np.abs(frame[~recorded]).max(), 1e-5 * largest_sample, f"alpha {alpha}")
            np.testing.assert_allclose(frame[recorded], self.y, atol=1e-5)
        model = L1Extrapolation(self.transformer, INFO, alpha=0.9, iterations=20)
        frame = model.extrapolate(self.low_res_map).numpy()[0]
        self.assertGreater(np.abs(frame[~recorded]).max(), 0.01 * largest_sample)


if __name__ == "__main__":
    unittest.main()
