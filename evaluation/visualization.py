import gin
from scipy.constants import c as SPEED_OF_LIGHT

from utils.range_doppler import FIRST_RANGE_BIN


@gin.configurable
def resolution_calculation(
    start_frequency_GHz=59, end_frequency_GHz=63, chirp_repetition_time_s=0.000220, num_chirps=64
):
    """Returns the range resolution in m and the velocity resolution in m/s of the high-resolution frames."""
    c = SPEED_OF_LIGHT  # 299792458 m/s
    B = (end_frequency_GHz - start_frequency_GHz) * 1e9  # bandwidth
    f_c = 0.5 * (start_frequency_GHz + end_frequency_GHz) * 1e9  # mean carrier frequency
    range_resolution = c / (2 * B)
    velocity_resolution = c / (2 * f_c) / (chirp_repetition_time_s * num_chirps)

    return range_resolution, velocity_resolution


def get_extent(bin_width_range, bin_width_vel, num_range_bins, num_vel_bins):
    """
    Parameter `extent` of matplotlib.pyplot.imshow (bin centers at the pixel centers) for a range-Doppler map
    with an even number of fast-time samples and chirps (after zero-padding), without the DC range bin (the
    first row is range bin FIRST_RANGE_BIN, see utils/range_doppler.py) and with fftshift on the Doppler axis.
    """

    range_low = bin_width_range * (FIRST_RANGE_BIN - 0.5)
    range_high = bin_width_range * (FIRST_RANGE_BIN + num_range_bins - 0.5)
    vel_low = bin_width_vel * (-(num_vel_bins / 2) - 0.5)
    vel_high = bin_width_vel * (num_vel_bins / 2 - 1 + 0.5)

    return [vel_low, vel_high, range_low, range_high]
