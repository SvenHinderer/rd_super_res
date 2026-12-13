"""
Detection-oriented evaluation of super-resolved range-Doppler maps.

There is no ground truth for the targets in the measured data. The CA-CFAR detections in the
high-resolution (hr) map therefore serve as reference for the detections in the super-resolved
(sr) map. For each design false-alarm rate, the following quantities are counted:

    * Peaks: CFAR detections that are local maxima of the power in their 3 x 3 neighborhood.
    * Detected hr peaks: hr peaks with a CFAR detection of the sr map within +- tolerance bins in
      range and Doppler. The ratio (detected hr peaks) / (hr peaks) is the detection rate with
      respect to the hr map, 1 - ratio is the rate of lost targets. It is given as a function of
      the SNR of the hr peak, i.e. its power relative to the CFAR noise estimate.
    * False sr peaks: sr peaks without any CFAR detection of the hr map within +- tolerance bins,
      i.e. structures that the hr map does not support. It is given as a function of the apparent
      SNR of the sr peak.
    * Empirical false-alarm rate: fraction of detections in a region of the map that is assumed
      to be free of targets (far range and high velocity), for both maps. If the region is free
      of targets and the noise is as assumed by CA-CFAR, the value of the hr map equals the design
      false-alarm rate.

The localization error needs the true target positions; it is measured with injected point targets
in evaluation/resolution.py.
"""

import gin
import numpy as np
import tensorflow as tf

from cfar import ca_cfar_alpha, get_ca_cfar_noise_fn
from evaluation.visualization import resolution_calculation
from utils import helpers as hlp
from utils.range_doppler import FIRST_RANGE_BIN, first_evaluated_row


def format_rate(rate_fa):
    """Key of a false-alarm rate in the results, e.g. '1e-04'."""
    return f"{rate_fa:.0e}"


@gin.configurable
class DetectionEvaluator:
    def __init__(
        self,
        shape_map,
        rates_fa=(1e-3, 1e-4, 1e-5, 1e-6),
        guard_cells=(2, 2),
        training_cells=(5, 5),
        tolerance_bins=1,
        snr_bin_edges_db=(9, 12, 15, 18, 21, 24, 27, 30, 35, 40),
        noise_region_range_min_m=6.0,
        noise_region_velocity_min_mps=3.5,
        min_range_m=None,
    ):
        """
        Args:
            shape_map: (range bins, Doppler bins) of the high-resolution map
            rates_fa: design false-alarm rates of the CA-CFAR detector
            guard_cells: width of the guard cell band (range, Doppler)
            training_cells: width of the reference cell band (range, Doppler)
            tolerance_bins: maximum distance in bins (in range and in Doppler) between corresponding
                detections of the two maps
            snr_bin_edges_db: edges of the SNR intervals in dB. The first interval contains all values
                below the first edge, the last interval all values above the last edge.
            noise_region_range_min_m: the region for the empirical false-alarm rate contains the bins
                with at least this range ...
            noise_region_velocity_min_mps: ... and at least this absolute velocity. Bins whose reference
                cells are not completely inside the map are excluded.
            min_range_m: the range bins below this range (coupling between the transmit and receive antennas)
                are removed from both maps before the CFAR, as in LossWrapper. None: all range bins.
        """

        self.rates_fa = [float(rate) for rate in rates_fa]
        self.tolerance_bins = int(tolerance_bins)
        self.snr_bin_edges_db = [float(edge) for edge in snr_bin_edges_db]
        self._num_snr_bins = len(self.snr_bin_edges_db) + 1

        self._noise_fn, num_reference_cells = get_ca_cfar_noise_fn(guard_cells, training_cells)
        self._alphas = [ca_cfar_alpha(num_reference_cells, rate) for rate in self.rates_fa]

        # region that is assumed to be free of targets, without the bins whose reference cells leave the map
        self.range_res, self.velocity_res = resolution_calculation()
        self.first_row = first_evaluated_row(min_range_m, self.range_res)
        num_range_bins, num_doppler_bins = shape_map[0] - self.first_row, shape_map[1]
        rows, cols = np.arange(num_range_bins), np.arange(num_doppler_bins)
        ranges = self.range_res * (rows + self.first_row + FIRST_RANGE_BIN)
        velocities = self.velocity_res * (cols - num_doppler_bins // 2)
        margin_r, margin_d = guard_cells[0] + training_cells[0], guard_cells[1] + training_cells[1]
        inside_r = (rows >= margin_r) & (rows < num_range_bins - margin_r)
        inside_d = (cols >= margin_d) & (cols < num_doppler_bins - margin_d)
        region = np.outer(
            (ranges >= noise_region_range_min_m) & inside_r,
            (np.abs(velocities) >= noise_region_velocity_min_mps) & inside_d,
        )
        self._noise_region = tf.constant(region[np.newaxis, :, :, np.newaxis])
        self._noise_region_info = {
            "range_min_m": float(noise_region_range_min_m),
            "velocity_min_mps": float(noise_region_velocity_min_mps),
            "num_bins_per_map": int(region.sum()),
        }

        self._counts = None
        self._num_maps = 0

    def _dilate(self, mask):
        """True for all bins with a True bin of `mask` within the tolerance."""
        size = 2 * self.tolerance_bins + 1
        return tf.nn.max_pool2d(tf.cast(mask, tf.float32), ksize=size, strides=1, padding="SAME") > 0.5

    def _count_per_snr_bin(self, mask, snr_bins):
        """Number of True bins of `mask` in each SNR interval, summed over the batch."""
        return tf.math.unsorted_segment_sum(
            tf.cast(tf.reshape(mask, [-1]), tf.int64), tf.reshape(snr_bins, [-1]), self._num_snr_bins
        )

    def _cfar(self, amp):
        """Power, CA-CFAR noise estimate, index of the SNR interval and local maxima (3 x 3) of each bin."""
        power, noise = self._noise_fn(amp)
        snr = 10.0 * (hlp.log10_clamped(power, 1e-30) - hlp.log10_clamped(noise, 1e-30))
        snr_bins = tf.raw_ops.Bucketize(input=snr, boundaries=self.snr_bin_edges_db)
        local_max = power >= tf.nn.max_pool2d(power, ksize=3, strides=1, padding="SAME")
        return power, noise, snr_bins, local_max

    @tf.function(reduce_retracing=True)
    def _count(self, hr_amp, sr_amp):
        power_hr, noise_hr, snr_bins_hr, local_max_hr = self._cfar(hr_amp)
        power_sr, noise_sr, snr_bins_sr, local_max_sr = self._cfar(sr_amp)

        counts = []
        for alpha in self._alphas:
            mask_hr = power_hr > alpha * noise_hr
            mask_sr = power_sr > alpha * noise_sr
            peaks_hr = mask_hr & local_max_hr
            peaks_sr = mask_sr & local_max_sr

            detected_hr = peaks_hr & self._dilate(mask_sr)
            false_sr = peaks_sr & tf.logical_not(self._dilate(mask_hr))

            counts.append(
                {
                    "hr_peaks": self._count_per_snr_bin(peaks_hr, snr_bins_hr),
                    "hr_peaks_detected": self._count_per_snr_bin(detected_hr, snr_bins_hr),
                    "sr_peaks": self._count_per_snr_bin(peaks_sr, snr_bins_sr),
                    "sr_peaks_false": self._count_per_snr_bin(false_sr, snr_bins_sr),
                    "hr_detections": tf.math.count_nonzero(mask_hr),
                    "sr_detections": tf.math.count_nonzero(mask_sr),
                    "noise_region_alarms_hr": tf.math.count_nonzero(mask_hr & self._noise_region),
                    "noise_region_alarms_sr": tf.math.count_nonzero(mask_sr & self._noise_region),
                }
            )

        return counts

    def update(self, hr_amp, sr_amp):
        """
        Args:
            hr_amp, sr_amp: linear-scale magnitudes of the high-resolution and the super-resolved maps,
                shape (batch, range bins, Doppler bins, 1)
        """

        hr_amp, sr_amp = hr_amp[:, self.first_row :], sr_amp[:, self.first_row :]  # minimum range
        counts = [{key: value.numpy() for key, value in c.items()} for c in self._count(hr_amp, sr_amp)]
        if self._counts is not None:
            counts = [{key: total[key] + new[key] for key in total} for total, new in zip(self._counts, counts)]
        self._counts = counts
        self._num_maps += int(hr_amp.shape[0])

    def result(self):
        """Returns the counts and the derived rates as dict that can be saved as json."""

        def ratio(numerator, denominator):
            return float(numerator) / float(denominator) if denominator > 0 else None

        num_region_bins = self._noise_region_info["num_bins_per_map"] * self._num_maps
        results = {}
        for rate_fa, counts in zip(self.rates_fa, self._counts):
            hr_peaks, detected = counts["hr_peaks"], counts["hr_peaks_detected"]
            sr_peaks, false = counts["sr_peaks"], counts["sr_peaks_false"]
            results[format_rate(rate_fa)] = {
                "design_rate_fa": rate_fa,
                # overall rates
                "detection_rate": ratio(detected.sum(), hr_peaks.sum()),
                "false_peak_rate": ratio(false.sum(), sr_peaks.sum()),
                "false_peaks_per_map": ratio(false.sum(), self._num_maps),
                "hr_peaks_per_map": ratio(hr_peaks.sum(), self._num_maps),
                "sr_peaks_per_map": ratio(sr_peaks.sum(), self._num_maps),
                "hr_detections_per_map": ratio(counts["hr_detections"], self._num_maps),
                "sr_detections_per_map": ratio(counts["sr_detections"], self._num_maps),
                # empirical false-alarm rate in the region that is assumed to be free of targets
                "noise_region_alarms_hr": int(counts["noise_region_alarms_hr"]),
                "noise_region_alarms_sr": int(counts["noise_region_alarms_sr"]),
                "empirical_rate_fa_hr": ratio(counts["noise_region_alarms_hr"], num_region_bins),
                "empirical_rate_fa_sr": ratio(counts["noise_region_alarms_sr"], num_region_bins),
                # counts per SNR interval
                "hr_peaks": hr_peaks.tolist(),
                "hr_peaks_detected": detected.tolist(),
                "sr_peaks": sr_peaks.tolist(),
                "sr_peaks_false": false.tolist(),
            }

        return {
            "num_maps": self._num_maps,
            "tolerance_bins": self.tolerance_bins,
            "snr_bin_edges_db": self.snr_bin_edges_db,
            "noise_region": dict(self._noise_region_info, num_bins=num_region_bins),
            "rates_fa": results,
        }
