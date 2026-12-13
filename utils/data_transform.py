import gin
import tensorflow as tf

import utils.helpers as hlp
from utils.range_doppler import FIRST_RANGE_BIN


class Log10Compression:
    """log10 of the magnitudes, clamped at 1e-12"""

    def compress(self, magnitude):
        return hlp.log10_clamped(magnitude)

    def decompress(self, data):
        return tf.pow(10.0, data)


@gin.configurable
class PowerLawCompression:
    """magnitude^exponent"""

    def __init__(self, exponent):
        if not (0 <= exponent <= 1):
            raise ValueError(f"Exponent must be 0 <= exponent <= 1, but exponent {exponent} was provided!")
        self._exponent_comp = tf.constant(exponent, dtype=tf.float32)
        self._exponent_decomp = tf.constant(1 / exponent, dtype=tf.float32)

    def compress(self, magnitude):
        return tf.pow(magnitude, self._exponent_comp)

    def decompress(self, data):
        return tf.pow(data, self._exponent_decomp)


compression_types = {"log10": Log10Compression, "power_law": PowerLawCompression}


@gin.configurable
class DataTransformer:
    """
    Real-valued representation of the complex range-Doppler maps, in which the models work:
        forward:     complex maps -> magnitudes -> compression (the target, and the input without phase)
        model_input: complex input frames -> model input: forward, with phase_input followed by the cosine and
                     the sine of the phase of each frame
        backward:    model output -> linear-scale magnitudes (compression undone)
    Tensors have the channels in the last axis: the input frames in time order (the most recent frame last),
    with phase_input the compressed magnitudes of all frames, then their cosines, then their sines.
    """

    def __init__(self, compression_type, meta_data_ds=None, phase_input=False):
        """
        Args:
            compression_type: 'log10', 'power_law' or None (linear magnitudes)
            meta_data_ds: dataset_info of DatasetLoader.load_datasets, needed by get_data_shapes
            phase_input: whether the model input contains the phase of the frames (cosine and sine channels)
        """
        if compression_type is not None and compression_type not in compression_types:
            raise NotImplementedError(f"There is no implementation for compression '{compression_type}'!")

        self._meta_data_ds = meta_data_ds
        self._compression_type = compression_type
        self._compression = compression_types[compression_type]() if compression_type is not None else None
        self.phase_input = bool(phase_input)

    def get_data_shapes(self):
        """
        Returns a dict with the shapes (range bins, Doppler bins, channels) of the 'low_res' and 'high_res' maps.
        The rfft of N samples has N / 2 + 1 range bins, of which the DC bin is dropped (see utils/range_doppler.py).
        The low-res. channels are those of the model input: the frames, with phase_input three times the frames.
        """
        meta = self._meta_data_ds
        pad = meta["paddings_low_res"]  # None without zero-padding
        samples_low_res = meta["num_samples"] - sum(meta["discarded_samples"]) + (sum(pad["samples"]) if pad else 0)
        chirps_low_res = meta["num_chirps"] - sum(meta["discarded_chirps"]) + (sum(pad["chirps"]) if pad else 0)
        channels = meta["num_frames"] * (3 if self.phase_input else 1)
        return {
            "low_res": (samples_low_res // 2 + 1 - FIRST_RANGE_BIN, chirps_low_res, channels),
            "high_res": (meta["num_samples"] // 2 + 1 - FIRST_RANGE_BIN, meta["num_chirps"], 1),
        }

    def compress(self, magnitude):
        """Linear-scale magnitudes -> compressed magnitudes."""
        if self._compression is None:
            return magnitude
        return self._compression.compress(magnitude)

    def forward(self, data_cplx):
        """Complex maps -> compressed magnitudes: the target of the model (and its input without phase_input)."""
        return self.compress(tf.abs(data_cplx))

    def model_input(self, data_cplx):
        """
        Complex input frames -> input of the model: the compressed magnitudes of the frames, with phase_input
        followed by the cosine and the sine of the phase of each frame (bins with magnitude 0 get the phase 0).
        """
        magnitudes = self.forward(data_cplx)
        if not self.phase_input:
            return magnitudes
        phase = tf.math.angle(data_cplx)
        return tf.concat([magnitudes, tf.cos(phase), tf.sin(phase)], axis=-1)

    def backward(self, data):
        """Model output (or forward of maps) -> linear-scale magnitudes."""
        if self._compression_type != "log10":
            data = tf.maximum(data, 0.0)  # linear and power-law magnitudes are non-negative
        if self._compression is None:
            return data
        return self._compression.decompress(data)

    def get_last_frame(self, data):
        """The compressed magnitudes of the most recent input frame (the last of the magnitude channels)."""
        last = self._meta_data_ds["num_frames"] if self.phase_input else data.shape[-1]
        return data[..., last - 1 : last]
