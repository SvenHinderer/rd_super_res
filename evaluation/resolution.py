"""
Test how well range-Doppler maps locate individual targets and resolve closely spaced pairs.

Reconstruction metrics measure how closely a super-resolved (sr) map matches the measured
high-resolution (hr) map. To determine whether two nearby peaks correspond to two distinct
targets, we also need to know where the targets are.

We add synthetic point targets to recorded radar frames. This gives us known target positions
while preserving the noise, clutter and pedestrian returns in each scene. We draw ranges and
velocities from continuous distributions so that targets can fall between bins. A fixed random
seed makes the target configurations reproducible across runs.

We evaluate the hr and sr maps in both tests. We also evaluate the low-resolution (lr) map
when zero-padding places it on the hr grid. In that case, the hr and lr maps of the
synthetic targets alone also serve as noise-free references. The test supports single-frame
models only.

Resolution criteria
-------------------
For a single target, we look for the strongest peak in a 3 x 3 window around the expected
position and check that it is a local maximum. We then fit a parabola along each axis using
the magnitudes in dB at the peak and its two immediate neighbors. The vertex gives the
sub-bin position used to compute the range and velocity errors. The distance between the
two points 3 dB below the vertex gives the main-lobe width.

For a pair, we give the targets equal amplitudes and independent random phases. We vary
either their range separation at a common velocity or their velocity separation at a common
range. We express separation in units of lr resolution. Each unit spans `factor` hr bins
and corresponds to c / (2 B_lr) in range or lambda / (2 M_lr T_n) in velocity, where B_lr
and M_lr are the retained bandwidth and chirp count, and lambda is the center wavelength.

We take a one-dimensional cut along the axis of separation and find the local maximum
nearest each expected position. We count the pair as resolved if all three conditions hold.

    * Each maximum lies within `tolerance_bins` of its target.
    * The maxima are distinct, with at least one bin between them.
    * The minimum between the peaks is at least `dip_db` below the weaker peak.

Noise and clutter can produce peaks near the expected positions even without the targets.
To exclude these peaks, we run each method once more on the original frame. In both tests,
each accepted peak must exceed the original magnitude at the same bin by more than
`min_rise_db`. Setting `min_rise_db` to None disables this check.

Signal model
------------
Let m index the N samples in a chirp and n index the M chirps in a frame, both starting at
zero. Samples are T_m apart and successive chirps start T_n apart. Each chirp sweeps a
bandwidth B in T_chirp = N T_m, starting at f_0 = 59 GHz. The velocity axis uses the chirp's
center frequency, f_c = f_0 + B / 2 = 61 GHz. We write c for the speed of light.

Target k has amplitude A_k, random phase phi_k, constant radial velocity v_k and range r_k
at the midpoint of the frame. The hr and lr frames share this midpoint. At chirp n, the
target's range and the two contributions to its beat frequency are

    r_k(n) = r_k + v_k (n - (M - 1) / 2) T_n
    f_R,k(n) = 2 B r_k(n) / (c T_chirp)
    f_D,k = 2 f_0 v_k / c

Adding K targets to the measured baseband signal nu(m, n) gives

    x(m, n) = nu(m, n) + sum_k A_k cos(phi_k - 2 pi [f_R,k(n) m T_m + f_D,k (m T_m + n T_n)])

Range migration. As a target moves between chirps, its range changes by 1.02e-3 hr range
bins per chirp for each hr velocity bin. At the highest speed tested (4.7 m/s, or 27 bins),
the target moves about 1.8 hr range bins over 64 chirps.

Range-Doppler coupling. Within a chirp, f_D,k shifts the range peak by about 3 mm per m/s
of radial velocity. We therefore measure range errors relative to the apparent range
r_k + f_0 v_k T_chirp / B in every map. For a pair separated in velocity, the two apparent
ranges differ slightly. We take the velocity cut at the bin nearest their midpoint.

Within each chirp, we hold r_k(n) fixed while retaining the Doppler term. Accounting for
the additional displacement v_k m T_m in f_R,k would change the phase by at most
2 B |v_k| T_chirp / c cycles, or 0.025 cycles at 4.7 m/s.

Map generation and SNR
----------------------
We process synthetic and recorded frames identically. For the lr map, we first retain only
the central samples and chirps. We subtract each chirp's mean over the retained samples,
apply Hamming windows, zero-pad where required, compute the FFTs and discard the DC range
bin. These operations are linear, so we can process the targets and the recording separately
and add their complex maps.

We choose A_k so that a stationary target at a bin center would reach the requested peak
signal-to-noise ratio (SNR) in the hr map. We estimate the noise power from the measured hr
map at the target's apparent range bin. For a pair, we average the two noise estimates.

Motion of the hand-held radar spreads static clutter across several bins near zero velocity.
We keep targets at least `margin_zero_doppler_bins` away from zero. To keep the CA-CFAR
reference window clear of the clutter ridge, we take the median of the CA-CFAR noise
estimates over Doppler bins at least `noise_doppler_bins` from zero.

The peak SNR can fall below the requested value when a target lies between bins or moves
across range bins during the frame. The lr map also has less processing gain because it
uses fewer samples per chirp and fewer chirps per frame.
"""

import collections
import logging
import math

import gin
import numpy as np
import tensorflow as tf

from cfar import get_ca_cfar_noise_fn
from evaluation.visualization import resolution_calculation
from utils.range_doppler import FIRST_RANGE_BIN, rD_processing

logger = logging.getLogger(__name__)

METHODS = ("high_res", "low_res", "super_res")
NOISE_FREE = ("high_res", "low_res")
KINDS = ("single", "range", "doppler")  # single target, pairs separated in range and in velocity
EXAMPLE_KEYS = ("maps", "example", "kind", "separation", "snr_db", "method", "origin", "targets")


def _to_db(magnitude):
    return 20.0 * np.log10(np.maximum(magnitude, 1e-12))


def _stat(values, fn):
    """fn of the finite values, None if there are none."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(fn(values)) if values.size else None


def _rms(values):
    return _stat(values, lambda v: np.sqrt(np.mean(v**2)))


def _mean(values):
    return _stat(values, np.mean)


def _median(values):
    return _stat(values, np.median)


def refine_peak(cut_db, index):
    """
    Sub-bin position of the maximum at `index` of a cut (dB): vertex of the parabola through the maximum and
    its two neighbors, at most 0.5 bins from `index`.
    """
    if index <= 0 or index >= len(cut_db) - 1:
        return float(index)
    left, center, right = cut_db[index - 1], cut_db[index], cut_db[index + 1]
    denominator = left - 2.0 * center + right
    if denominator >= 0.0:  # no maximum
        return float(index)
    return index + float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def width_3db(cut_db, index):
    """
    Width (in bins) of the main lobe at the maximum `index` of a cut (dB) at 3 dB below the peak, from the
    parabola through the dB magnitudes of the maximum and its two neighbors.
    """
    if index <= 0 or index >= len(cut_db) - 1:
        return None
    curvature = 0.5 * (cut_db[index - 1] - 2.0 * cut_db[index] + cut_db[index + 1])
    if curvature >= 0.0:
        return None
    return 2.0 * math.sqrt(3.0 / -curvature)


def local_maxima(cut_db):
    """Indices of the local maxima of a cut (not at the borders)."""
    c = cut_db
    return np.nonzero((c[1:-1] >= c[:-2]) & (c[1:-1] > c[2:]))[0] + 1


def resolve_pair(cut_db, x_1, x_2, tolerance, dip_db, rise_db=None, min_rise_db=0.0):
    """
    Whether two targets at the continuous positions x_1 < x_2 (in bins) of a cut (dB) are resolved.

    Args:
        rise_db: None or the cut minus the same cut of the map without the targets (dB). Both maxima must
            then be raised by the targets by more than min_rise_db.

    Returns:
        (resolved, (peak_1, peak_2)): the sub-bin positions of the two maxima if resolved, else None
    """
    maxima = local_maxima(cut_db)
    if maxima.size < 2:
        return False, None
    p_1 = maxima[np.argmin(np.abs(maxima - x_1))]
    p_2 = maxima[np.argmin(np.abs(maxima - x_2))]
    if p_2 - p_1 < 2 or abs(p_1 - x_1) > tolerance or abs(p_2 - x_2) > tolerance:
        return False, None
    if rise_db is not None and min(rise_db[p_1], rise_db[p_2]) <= min_rise_db:
        return False, None
    dip = cut_db[p_1 + 1 : p_2].min()
    if dip > min(cut_db[p_1], cut_db[p_2]) - dip_db:
        return False, None
    return True, (refine_peak(cut_db, p_1), refine_peak(cut_db, p_2))


@gin.configurable
class ResolutionEvaluator:
    def __init__(
        self,
        dataset_info,
        num_maps=400,
        snr_levels_db=(10.0, 15.0, 20.0, 30.0),
        separations=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0),
        dip_db=3.0,
        tolerance_bins=1.0,
        min_rise_db=1.0,
        guard_cells=(2, 2),
        training_cells=(5, 5),
        margin_range_bins=16,
        margin_doppler_bins=4,
        margin_zero_doppler_bins=12,
        noise_doppler_bins=16,
        sample_rate_hz=2.56e6,
        num_example_maps=3,
        example_separations=(1.0, 1.5, 2.0),
        example_half_size=(16, 10),
        seed=0,
    ):
        """
        Args:
            dataset_info: metadata of the dataset as returned by DatasetLoader.load_datasets
            num_maps: number of test examples that are used, evenly spread over the test set
            snr_levels_db: peak SNR of each target in the high-resolution map (target in the center of a bin)
            separations: distances of the two targets in units of the resolution of the low-resolution frame
            dip_db: minimum drop of the magnitude between two resolved targets
            tolerance_bins: maximum distance (in hr bins) between a target and its maximum
            min_rise_db: a maximum counts only if the targets raise it by more than this value, i.e. if it is
                that much above the map of the same method for the measured frame without the targets (see the
                module docstring; 0: just higher). None: no such condition.
            guard_cells, training_cells: CA-CFAR reference window for the noise estimate of the SNR
            margin_range_bins: targets are placed at least this number of hr bins away from the first
                and the last range bin
            margin_doppler_bins: targets are placed at least this number of hr bins away from the borders of
                the Doppler axis
            margin_zero_doppler_bins: targets are placed at least this number of hr bins away from zero velocity.
                The motion of the hand-held radar spreads the static clutter over the neighboring Doppler bins.
            noise_doppler_bins: the noise reference of the SNR uses the Doppler bins at least this number of
                bins from zero velocity (the CA-CFAR reference window reaches guard + training bins)
            sample_rate_hz: sampling rate of the fast-time samples, 1 / T_m
            num_example_maps: for this number of test examples, the maps around the injected targets are
                saved for the figures (single target and the pairs with example_separations, all SNR values)
            example_separations: separations (in units of the lr resolution) of the saved pairs
            example_half_size: the saved maps extend this number of hr bins (range, Doppler) to both sides
                of the center of the targets
            seed: seed of the positions and phases of the targets
        """

        self.num_maps = int(num_maps)
        self.snr_levels_db = [float(snr) for snr in snr_levels_db]
        self.separations = [float(sep) for sep in separations]
        self.dip_db = float(dip_db)
        self.tolerance = float(tolerance_bins)
        self.min_rise_db = None if min_rise_db is None else float(min_rise_db)
        self.margin_r = float(margin_range_bins)
        self.margin_d = float(margin_doppler_bins)
        self.margin_zero = float(margin_zero_doppler_bins)
        self.noise_doppler_bins = int(noise_doppler_bins)
        self.seed = seed
        self.num_example_maps = int(num_example_maps)
        self.example_separations = [float(sep) for sep in example_separations]
        self.example_half_size = (int(example_half_size[0]), int(example_half_size[1]))

        self.num_samples = int(dataset_info["num_samples"])
        self.num_chirps = int(dataset_info["num_chirps"])  # = Doppler bins of the hr map
        self.num_range_bins = self.num_samples // 2  # range bins 1 ... N/2, the DC bin is dropped
        self._doppler_zero = self.num_chirps // 2  # bin of zero velocity (fftshift)
        # Doppler bins of the noise reference, away from the clutter ridge
        self._far_doppler = np.abs(np.arange(self.num_chirps) - self._doppler_zero) >= self.noise_doppler_bins
        if not np.any(self._far_doppler):
            raise ValueError(f"No Doppler bin is {noise_doppler_bins} bins away from zero velocity.")
        self._noise_fn, _ = get_ca_cfar_noise_fn(guard_cells, training_cells)
        if not gin.query_parameter("rD_processing.whether_fftshift"):
            raise ValueError("The resolution test needs rD_processing.whether_fftshift = True!")

        self._discarded_samples = [int(v) for v in dataset_info["discarded_samples"]]
        self._discarded_chirps = [int(v) for v in dataset_info["discarded_chirps"]]
        self._paddings = dataset_info["paddings_low_res"]
        self.factor = int(dataset_info["factor_downsampling"])

        # bin widths of the hr map
        self.range_res, self.velocity_res = resolution_calculation()
        # Doppler shift within a chirp (range-Doppler coupling): with f_D T_n = (v / dv) / M cycles per
        # chirp, the phase advances by f_D T_m = (v / dv) / M * T_m / T_n cycles per fast-time sample.
        # The peak moves by f_0 v T_chirp / B in range, i.e. by `coupling` range bins per velocity bin.
        chirp_repetition_time = gin.query_parameter("resolution_calculation.chirp_repetition_time_s")
        self._intra_chirp = 1.0 / (sample_rate_hz * chirp_repetition_time)  # T_m / T_n
        # The velocity bins are defined at the center frequency f_c, but the carrier term uses f_0:
        # f_0 / f_c converts a velocity bin into the carrier's Doppler frequency. The range change
        # between the chirps adds the rest of the phase shift.
        start_ghz = gin.query_parameter("resolution_calculation.start_frequency_GHz")
        end_ghz = gin.query_parameter("resolution_calculation.end_frequency_GHz")
        self._carrier_ratio = start_ghz / (0.5 * (start_ghz + end_ghz))  # f_0 / f_c
        self.coupling = self.num_samples * self._intra_chirp / self.num_chirps * self._carrier_ratio
        # range migration v T_n per chirp: `migration` range bins per chirp and velocity bin
        self.migration = self.velocity_res * chirp_repetition_time / self.range_res

        # largest velocity of a target (in bins); the targets of a pair lie between margin_zero and it
        self._max_velocity = self._doppler_zero - 1 - self.margin_d
        if max(self.separations) * self.factor > self._max_velocity - self.margin_zero:  # see _positions
            raise ValueError("The largest separation does not fit on one side of zero velocity!")

        # peak of a stationary target (no range-Doppler coupling) with amplitude 1 in the center of a bin, and
        # check of the signal model
        r_test = self.num_range_bins // 3
        hr_test, lr_test = self._target_maps(np.array([[float(r_test)]]), np.zeros((1, 1)), np.zeros((1, 1)))
        self._lr_on_hr_grid = lr_test.shape[1:3] == hr_test.shape[1:3]  # lr map zero-padded
        hr_test = np.abs(hr_test[0, :, :, 0].numpy())
        peak = np.unravel_index(np.argmax(hr_test), hr_test.shape)
        if tuple(int(p) for p in peak) != (r_test, self._doppler_zero):
            raise RuntimeError(f"Injected target at bin {(r_test, self._doppler_zero)} appears at bin {peak}!")
        self._unit_peak = float(hr_test.max())

        # check of the range-Doppler coupling: a fast target appears at its apparent range
        r_test, v_test = float(self.num_range_bins // 3), float(self._max_velocity)
        hr_test, _ = self._target_maps(np.array([[r_test]]), np.array([[v_test]]), np.zeros((1, 1)))
        found = self._single(_to_db(np.abs(hr_test[0, :, :, 0].numpy())), r_test, v_test)
        if found is None or abs(found["error_range"]) > 0.05 or abs(found["error_doppler"]) > 0.05:
            raise RuntimeError(f"Range-Doppler coupling of the injected targets is wrong: {found}")

    # ------------------------------------------------------------------ targets

    def _target_signal(self, range_bins, velocity_bins, phases):
        """
        Real high-res. frames (batch, chirps, samples) of point targets with amplitude 1, see the signal model
        in the module docstring, before the removal of the mean of each chirp.

        Args:
            range_bins, velocity_bins, phases: arrays (batch, K) with r_k at the center of the frame as map row
                (in range bins: row i is at the range (i + FIRST_RANGE_BIN) dr, the DC bin is dropped), v_k / dv
                and phi_k of the K targets of each example (continuous values)
        """
        m = np.arange(self.num_samples, dtype=np.float64)  # fast time
        n = np.arange(self.num_chirps, dtype=np.float64)  # slow time
        n_center = (self.num_chirps - 1) / 2.0
        signal = np.zeros((range_bins.shape[0], self.num_chirps, self.num_samples))
        for k in range(range_bins.shape[1]):
            # range in range bins (frequency index of the range FFT) of chirp n, with the range migration
            r_n = (
                range_bins[:, k, None, None]
                + FIRST_RANGE_BIN
                + self.migration * velocity_bins[:, k, None, None] * (n[None, :, None] - n_center)
            )
            f_range = r_n / self.num_samples  # 2 B r(n) / (T_chirp c) T_m
            f_doppler = self._carrier_ratio * velocity_bins[:, k, None, None] / self.num_chirps  # 2 f_0 v / c T_n
            cycles = f_range * m[None, None, :] + f_doppler * (n[None, :, None] + self._intra_chirp * m[None, None, :])
            signal += np.cos(-2.0 * np.pi * cycles + phases[:, k, None, None])
        return signal

    def _target_maps(self, range_bins, velocity_bins, phases):
        """
        Complex hr and lr maps (batch, range bins, Doppler bins, 1) of point targets with amplitude 1
        (_target_signal), processed as by the data pipeline.
        """
        signal = self._target_signal(range_bins, velocity_bins, phases)
        # as DatasetCreator: truncate first, then remove the mean of each chirp over the kept samples
        (c_0, c_1), (s_0, s_1) = self._discarded_chirps, self._discarded_samples
        signal_low_res = signal[:, c_0 : self.num_chirps - c_1, s_0 : self.num_samples - s_1]
        signal_low_res = (signal_low_res - signal_low_res.mean(axis=2, keepdims=True)).astype(np.float32)
        signal = (signal - signal.mean(axis=2, keepdims=True)).astype(np.float32)

        # rD_processing treats the first axis as frames and returns (range bins, Doppler bins, frames)
        high_res = rD_processing(tf.constant(signal))
        low_res = rD_processing(tf.constant(signal_low_res), zero_paddings=self._paddings)
        return (
            tf.transpose(high_res, perm=[2, 0, 1])[..., tf.newaxis],
            tf.transpose(low_res, perm=[2, 0, 1])[..., tf.newaxis],
        )

    def _draw(self, rng, num):
        """
        Random numbers of the targets of `num` maps. The same numbers are used for all separations and
        SNR values (common random numbers), so that the curves over the separation are smooth.
        """
        return {
            "u_range": rng.uniform(0.0, 1.0, size=num),
            "u_doppler": rng.uniform(0.0, 1.0, size=num),
            "positive": rng.integers(0, 2, size=num).astype(bool),
            "phases": rng.uniform(0.0, 2.0 * np.pi, size=(num, 2)),
        }

    def _positions(self, draw, sep_range=0.0, sep_doppler=0.0):
        """
        Range and velocity (in hr bins, velocity relative to zero) of the first target, so that a second
        target at (r + sep_range, v + sep_doppler) is also inside the margins on the same side of zero.
        """
        r = self.margin_r + draw["u_range"] * (self.num_range_bins - 1 - 2 * self.margin_r - sep_range)
        low = self.margin_zero + draw["u_doppler"] * (self._max_velocity - self.margin_zero - sep_doppler)
        v = np.where(draw["positive"], low, -(low + sep_doppler))
        return r, v

    # ------------------------------------------------------------------ analysis

    def _single(self, map_db, r, v, rise_db=None):
        """
        Errors (in bins, with respect to the apparent range r + coupling * v) and 3 dB widths (in bins) of
        one target in one map (dB), or None if not found. rise_db: None or the map minus the map without the
        target (dB), for the condition min_rise_db.
        """
        r = r + self.coupling * v
        d = v + self._doppler_zero
        i_r, i_d = int(round(r)), int(round(d))
        window = map_db[i_r - 1 : i_r + 2, i_d - 1 : i_d + 2]
        j_r, j_d = np.unravel_index(np.argmax(window), window.shape)
        p_r, p_d = i_r - 1 + int(j_r), i_d - 1 + int(j_d)
        neighborhood = map_db[max(p_r - 1, 0) : p_r + 2, max(p_d - 1, 0) : p_d + 2]
        if map_db[p_r, p_d] < neighborhood.max():  # maximum of the window is not a local maximum
            return None
        if rise_db is not None and rise_db[p_r, p_d] <= self.min_rise_db:  # not raised by the target
            return None
        return {
            "error_range": refine_peak(map_db[:, p_d], p_r) - r,
            "error_doppler": refine_peak(map_db[p_r, :], p_d) - d,
            "width_range": width_3db(map_db[:, p_d], p_r),
            "width_doppler": width_3db(map_db[p_r, :], p_d),
        }

    def _pair(self, map_db, axis, r, v, sep, rise_db=None):
        """
        Whether two targets are resolved, and the errors (in bins) of their maxima along the axis, with
        respect to the apparent ranges r + coupling * v. rise_db: as for _single.
        """
        d = v + self._doppler_zero
        if axis == "range":
            r = r + self.coupling * v
            index, x_1, x_2 = (slice(None), int(round(d))), r, r + sep
        else:
            r = r + self.coupling * (v + 0.5 * sep)  # the apparent ranges differ by coupling * sep
            index, x_1, x_2 = (int(round(r)), slice(None)), d, d + sep
        rise = None if rise_db is None else rise_db[index]
        resolved, peaks = resolve_pair(map_db[index], x_1, x_2, self.tolerance, self.dip_db, rise, self.min_rise_db)
        errors = [peaks[0] - x_1, peaks[1] - x_2] if resolved else []
        return resolved, errors

    def _analyze(self, kind, map_db, r, v, sep, base_db=None):
        """
        _single for kind 'single', else _pair along the axis `kind`. base_db: None or the map (dB) of the same
        method for the measured frame without the targets, for the condition min_rise_db.
        """
        rise_db = None if base_db is None or self.min_rise_db is None else map_db - base_db
        if kind == "single":
            return self._single(map_db, r, v, rise_db)
        return self._pair(map_db, kind, r, v, sep, rise_db)

    # ------------------------------------------------------------------ saved maps for the figures

    def _store_example(self, examples, example, kind, separation, snr_db, method, map_db, targets):
        """
        Save the part of a map (dB) around the targets. targets: apparent positions (range bin, Doppler bin)
        of the targets.
        """
        center = np.mean(np.asarray(targets, dtype=float), axis=0)
        origin = [
            int(np.clip(round(c) - half, 0, size - 2 * half - 1))
            for c, half, size in zip(center, self.example_half_size, map_db.shape)
        ]
        (o_r, o_d), (h_r, h_d) = origin, self.example_half_size
        positions = np.full((2, 2), np.nan)
        positions[: len(targets)] = targets
        part = map_db[o_r : o_r + 2 * h_r + 1, o_d : o_d + 2 * h_d + 1].astype(np.float32)
        for key, value in zip(EXAMPLE_KEYS, (part, example, kind, separation, snr_db, method, origin, positions)):
            examples[key].append(value)

    def _examples_result(self, examples, test_positions):
        if not examples["maps"]:
            return None
        result = {key: np.asarray(value) for key, value in examples.items()}
        result["test_position"] = np.asarray(test_positions)[result["example"]]
        result.update(
            range_bin_m=self.range_res,
            first_range_bin=FIRST_RANGE_BIN,  # row i of a whole map is at the range (i + first_range_bin) * range_bin_m
            velocity_bin_mps=self.velocity_res,
            doppler_zero=self._doppler_zero,
            factor=self.factor,
        )
        return result

    # ------------------------------------------------------------------ evaluation

    def _magnitudes_db(self, eval_loop, low_res_cplx, high_res_cplx):
        """dB magnitudes (batch, range, Doppler) of the hr, lr and sr maps for complex lr and hr maps"""
        super_res = eval_loop.data_transformer.backward(eval_loop.predict(low_res_cplx))
        maps = {"high_res": tf.abs(high_res_cplx), "super_res": super_res}
        if self._lr_on_hr_grid:
            maps["low_res"] = tf.abs(low_res_cplx)
        return {key: _to_db(value[..., 0].numpy()) for key, value in maps.items()}

    def evaluate(self, eval_loop, dataset, num_examples):
        """
        Args:
            eval_loop: EvalLoop of the model (evaluation/evaluation.py)
            dataset: dataset of (low_res, high_res, info) batches
            num_examples: number of examples of the dataset

        Returns:
            dict with the results that can be saved as json, or None if the model has several input frames.
            The entry "examples" (not json) contains the saved maps around the targets for the figures:
            arrays "maps" (dB, num, range bins, Doppler bins), "example", "kind" ('single', 'range',
            'doppler'), "separation" (units of the lr resolution), "snr_db" (nan: target alone), "method"
            ('high_res', 'low_res', 'super_res', 'high_res_alone', 'low_res_alone'), "origin" (first range
            and Doppler bin of the saved part), "targets" (apparent positions in bins, nan for a single
            target), "test_position" (position of the example in the test set) and the bin widths.
        """

        positions = np.unique(np.linspace(0, num_examples - 1, min(self.num_maps, num_examples)).astype(int))
        test_positions = [int(p) for p in positions]
        selected_positions = set(test_positions)
        num_snr = len(self.snr_levels_db)
        examples = {key: [] for key in EXAMPLE_KEYS}

        # all random numbers are drawn in advance, so that they do not depend on the batch size
        rng = np.random.default_rng(self.seed)
        draws = {kind: self._draw(rng, len(positions)) for kind in KINDS}

        # lists over the examples of the results of _single (kind 'single') or _pair (kind = axis):
        # results[(kind, method, snr index, separation index)], results_free[(kind, method, separation index)]
        results, results_free = collections.defaultdict(list), collections.defaultdict(list)

        position, k_start = 0, 0
        for low_res_cplx, high_res_cplx, _ in dataset:
            if low_res_cplx.shape[-1] != 1:
                logger.info("The resolution test is only made for models with one input frame.")
                return None
            batch_size = int(low_res_cplx.shape[0])
            selected = [i for i in range(batch_size) if position + i in selected_positions]
            position += batch_size
            if not selected:
                continue
            num = len(selected)
            k = slice(k_start, k_start + num)  # examples of this batch in the draws
            k_start += num
            low_res_cplx = tf.gather(low_res_cplx, selected)
            high_res_cplx = tf.gather(high_res_cplx, selected)
            _, noise_hr = self._noise_fn(tf.abs(high_res_cplx))
            # noise reference of each range bin: median CA-CFAR noise estimate away from the clutter ridge
            noise_rows = np.median(noise_hr[..., 0].numpy()[:, :, self._far_doppler], axis=2)  # (batch, range bins)
            # maps of the measured frames without targets, for the condition min_rise_db
            base = None
            if self.min_rise_db is not None:
                base = self._magnitudes_db(eval_loop, low_res_cplx, high_res_cplx)
            # the maps of all SNR values are processed in one batch
            low_res_cplx = tf.tile(low_res_cplx, [num_snr, 1, 1, 1])
            high_res_cplx = tf.tile(high_res_cplx, [num_snr, 1, 1, 1])

            for kind in KINDS:
                draw = {key: value[k] for key, value in draws[kind].items()}
                for j, sep in enumerate([0.0] if kind == "single" else self.separations):
                    sep_bins = sep * self.factor
                    sep_r, sep_d = (sep_bins, 0.0) if kind == "range" else (0.0, sep_bins)
                    r, v = self._positions(draw, sep_range=sep_r, sep_doppler=sep_d)
                    num_targets = 1 if kind == "single" else 2
                    range_bins = np.stack([r, r + sep_r], axis=1)[:, :num_targets]
                    velocity_bins = np.stack([v, v + sep_d], axis=1)[:, :num_targets]
                    target_hr, target_lr = self._target_maps(range_bins, velocity_bins, draw["phases"][:, :num_targets])
                    apparent = range_bins + self.coupling * velocity_bins  # apparent ranges (map rows)

                    # SNR reference: noise of the range bin of the target, mean of both targets of a pair
                    noise = noise_rows[np.arange(num)[:, None], np.round(apparent).astype(int)]
                    noise = noise[:, 0] if num_targets == 1 else 0.5 * (noise[:, 0] + noise[:, 1])
                    amplitudes = np.concatenate(
                        [np.sqrt(10.0 ** (snr / 10.0) * noise) / self._unit_peak for snr in self.snr_levels_db]
                    )
                    # targets scaled by the amplitudes (num SNR * batch, SNR-major), added to the measured maps
                    scale = tf.cast(amplitudes, tf.complex64)[:, tf.newaxis, tf.newaxis, tf.newaxis]
                    maps = self._magnitudes_db(
                        eval_loop,
                        low_res_cplx + scale * tf.tile(target_lr, [num_snr, 1, 1, 1]),
                        high_res_cplx + scale * tf.tile(target_hr, [num_snr, 1, 1, 1]),
                    )
                    maps = {key: value.reshape(num_snr, num, *value.shape[1:]) for key, value in maps.items()}
                    free = {}  # targets alone
                    if self._lr_on_hr_grid:
                        free = {
                            "high_res": _to_db(np.abs(target_hr[..., 0].numpy())),
                            "low_res": _to_db(np.abs(target_lr[..., 0].numpy())),
                        }

                    for key, maps_db in maps.items():
                        base_db = [None] * num if base is None else base[key]
                        for s in range(num_snr):
                            results[(kind, key, s, j)].extend(
                                self._analyze(kind, maps_db[s, b], r[b], v[b], sep_bins, base_db[b]) for b in range(num)
                            )
                    for key, maps_db in free.items():
                        results_free[(kind, key, j)].extend(
                            self._analyze(kind, maps_db[b], r[b], v[b], sep_bins) for b in range(num)
                        )

                    if kind != "single" and not np.any(np.isclose(sep, self.example_separations)):
                        continue
                    for b in range(min(num, self.num_example_maps - k.start)):
                        g = k.start + b
                        targets = list(zip(apparent[b], velocity_bins[b] + self._doppler_zero))
                        for key, maps_db in maps.items():
                            for s, snr in enumerate(self.snr_levels_db):
                                self._store_example(examples, g, kind, sep, snr, key, maps_db[s, b], targets)
                        for key, maps_db in free.items():
                            self._store_example(examples, g, kind, sep, np.nan, f"{key}_alone", maps_db[b], targets)

        result = self._summary(len(positions), results, results_free)
        result["examples"] = self._examples_result(examples, test_positions)
        return result

    # ------------------------------------------------------------------ summary

    def _single_summary(self, results):
        """Summary of the single-target results (list of dicts or None) of one method and SNR."""
        found = [res for res in results if res is not None]
        dr, dv = self.range_res, self.velocity_res

        def values(key, scale):
            return [res[key] * scale if res[key] is not None else np.nan for res in found]

        width_r, width_v = values("width_range", dr), values("width_doppler", dv)
        return {
            "found_rate": len(found) / len(results) if results else None,
            "range_error_rmse_m": _rms(values("error_range", dr)),
            "range_error_bias_m": _mean(values("error_range", dr)),
            "velocity_error_rmse_mps": _rms(values("error_doppler", dv)),
            "velocity_error_bias_mps": _mean(values("error_doppler", dv)),
            "width_3db_range_m": _median(width_r),
            "width_3db_velocity_mps": _median(width_v),
            # fraction of the found targets with a width (maximum also along the cut)
            "width_valid_rate_range": float(np.mean(np.isfinite(width_r))) if found else None,
            "width_valid_rate_velocity": float(np.mean(np.isfinite(width_v))) if found else None,
        }

    def _pair_summary(self, results, axis):
        """
        Probability of resolution and RMS error (m or m/s) of the resolved targets, lists over the separations.
        results: per separation the list of (resolved, errors) of _pair.
        """
        scale = self.range_res if axis == "range" else self.velocity_res
        probability, error = [], []
        for res in results:
            probability.append(float(np.mean([resolved for resolved, _ in res])) if res else None)
            error.append(_rms([e * scale for _, errs in res for e in errs]))
        return {"probability_resolution": probability, f"error_rmse_{'m' if axis == 'range' else 'mps'}": error}

    def _summary(self, num_maps, results, results_free):
        snr_indices, sep_indices = range(len(self.snr_levels_db)), range(len(self.separations))
        methods = [key for key in METHODS if results[("single", key, 0, 0)]]
        noise_free = [key for key in NOISE_FREE if results_free[("single", key, 0)]]

        two_targets, two_targets_free = {}, {}
        for axis in ("range", "doppler"):
            two_targets[axis] = {}
            for key in methods:
                per_snr = [
                    self._pair_summary([results[(axis, key, s, j)] for j in sep_indices], axis) for s in snr_indices
                ]
                two_targets[axis][key] = {name: [summary[name] for summary in per_snr] for name in per_snr[0]}
            two_targets_free[axis] = {
                key: self._pair_summary([results_free[(axis, key, j)] for j in sep_indices], axis)
                for key in NOISE_FREE
                if results_free[(axis, key, 0)]
            }

        return {
            "num_maps": num_maps,
            "factor": self.factor,
            "snr_db": self.snr_levels_db,
            # SNR that is lost in the low-resolution frame (fewer samples and chirps)
            "snr_loss_low_res_db": 20.0 * math.log10(self.factor),
            "noise_doppler_bins": self.noise_doppler_bins,  # SNR reference away from the clutter ridge
            "range_bin_m": self.range_res,
            # shift of the apparent range per velocity (range-Doppler coupling), in m per m/s
            "coupling_m_per_mps": self.coupling * self.range_res / self.velocity_res,
            "velocity_bin_mps": self.velocity_res,
            "range_resolution_low_res_m": self.range_res * self.factor,
            "velocity_resolution_low_res_mps": self.velocity_res * self.factor,
            "separations_low_res": self.separations,
            "separations_range_m": [sep * self.factor * self.range_res for sep in self.separations],
            "separations_velocity_mps": [sep * self.factor * self.velocity_res for sep in self.separations],
            "dip_db": self.dip_db,
            "tolerance_bins": self.tolerance,
            "min_rise_db": self.min_rise_db,
            "methods": methods,
            # single target: per method a list over snr_db
            "single_target": {
                key: [self._single_summary(results[("single", key, s, 0)]) for s in snr_indices] for key in methods
            },
            "single_target_noise_free": {
                key: self._single_summary(results_free[("single", key, 0)]) for key in noise_free
            },
            # two targets: per axis and method, lists [snr][separation]
            "two_targets": two_targets,
            # target alone, without the measured frame: lists [separation]
            "two_targets_noise_free": two_targets_free,
        }
