"""
Baselines for range-Doppler super-resolution.

Non-learned baselines (no trainable weights):
    * 'Identity':      the low-resolution map of the current frame. With zero_padding = True
                       this is the "zero-padded FFT" baseline.
    * 'Interpolation': the low-resolution map of the current frame, interpolated to the
                       high-resolution grid (bicubic by default), with zero_padding = False.

Learned baseline:
    * 'UNet':          a plain convolutional U-Net.

All models work on the transformed data (magnitude -> compression, see utils/data_transform.py), the
interpolation therefore happens in the compressed (e.g. log) domain.
"""

import gin
import tensorflow as tf

from utils.data_transform import DataTransformer
from utils.range_doppler import FIRST_RANGE_BIN


def _apply_gain(x, gain, data_transformer: DataTransformer):
    """
    Multiply the linear-scale magnitudes that correspond to the transformed data x with `gain`.

    A low-resolution frame has 1 / sampling_rate of the fast-time samples and of the chirps of a high-resolution
    frame. With the unnormalized FFTs, the peak of a point target in the low-resolution map is lower by the
    factor sampling_rate^2 (coherent integration), noise and clutter that is diffuse in range and Doppler
    (incoherent) by the factor sampling_rate. `gain` can compensate one of these level differences.
    """

    if gain == 1.0:
        return x
    magnitude = data_transformer.backward(x)
    return data_transformer.compress(gain * magnitude)


# interpolation method -> (kernel of tf.raw_ops.ScaleAndTranslate, its support (radius) in input bins)
_KERNELS = {
    "bicubic": ("keyscubic", 2),
    "bilinear": ("triangle", 1),
    "lanczos3": ("lanczos3", 3),
    "lanczos5": ("lanczos5", 5),
}


def resize_to_bins(x, size, method="bicubic"):
    """
    Interpolate maps x (B, range bins, Doppler bins, C) to `size` = (range bins, Doppler bins) such that the
    bins of both maps lie at the same frequencies. Without zero-padding, low-res. bin i has the frequency of
    high-res. bin f i (f = size / input size):
        range:   row i is range bin i + FIRST_RANGE_BIN (rfft, the DC bin is dropped in both maps), so output
                 row o is taken at input row (o + 1) / f - 1;
        Doppler: both maps are fftshifted with zero velocity at bin M / 2, output bin o at input bin o / f.

    tf.image.resize is not used: with half-pixel centers it shifts the map by (f - 1) / 2 high-res. bins along both
    axes, with align_corners it changes the scale.

    Both axes are padded by the radius R of the kernel. The Doppler axis is periodic and is continued circularly.
    Along range, the spectrum of a real signal satisfies |X(-k, l)| = |X(k, -l)| (range bin k, Doppler bin l) and
    is periodic: the map is mirrored about zero range and about the last row (the Nyquist bin), and the mirrored
    rows have the opposite Doppler sign. The dropped DC bin is replaced by its neighbor, bin 1.
    Only output rows below low-res. row R - 1 depend on the replaced DC bin; for f = 2 they lie below the minimum
    range of the metrics (configs/config.gin, min_range_m), for f = 4 the weights of the DC bin in the evaluated
    rows are small.
    """
    if FIRST_RANGE_BIN != 1:
        raise NotImplementedError("resize_to_bins assumes that only the DC bin is dropped (FIRST_RANGE_BIN = 1).")
    kernel, pad = _KERNELS[method]
    # Doppler bin M / 2 + l -> M / 2 - l (zero velocity at bin M / 2; bin 0, the velocity -M / 2, stays)
    mirrored = tf.roll(tf.reverse(x, axis=[2]), shift=1, axis=2)
    below = [mirrored[:, k : k + 1] for k in range(pad - 2, -1, -1)] + [x[:, :1]]  # bins -(pad - 1), ..., -1, DC
    above = [mirrored[:, -k - 1 : -k] for k in range(1, pad + 1)]  # bins N/2 + 1, ..., N/2 + pad
    x = tf.concat([*below, x, *above], axis=1)
    x = tf.concat([x[:, :, -pad:], x, x[:, :, :pad]], axis=2)
    height_in, width_in = int(x.shape[1]) - 2 * pad, int(x.shape[2]) - 2 * pad
    scale = [size[0] / height_in, size[1] / width_in]
    # ScaleAndTranslate takes output bin o at input position (o + 0.5 - translation) / scale - 0.5 of the padded
    # map, which is (o + 1) / scale - 1 + pad for the translation -0.5 - scale (pad - 0.5) (range) and
    # o / scale + pad for the translation 0.5 - scale (pad + 0.5) (Doppler)
    translation = [-0.5 - scale[0] * (pad - 0.5), 0.5 - scale[1] * (pad + 0.5)]
    return tf.raw_ops.ScaleAndTranslate(
        images=x, size=size, scale=scale, translation=translation, kernel_type=kernel, antialias=False
    )


@gin.configurable
def interpolation_upsampling(data_transformer: DataTransformer, method="bicubic", gain=1.0):
    """
    Interpolates the most recent frame of the low-resolution input to the high-resolution bins with `method`
    ('bicubic' (Keys, a = -0.5, as tf.image.resize), 'bilinear', 'lanczos3', 'lanczos5'), see resize_to_bins.
    See _apply_gain for `gain`.
    """

    if method not in _KERNELS:
        raise ValueError(f"Interpolation method '{method}' is not supported, use one of {list(_KERNELS)}!")
    shapes_data = data_transformer.get_data_shapes()
    height_out, width_out, _ = shapes_data["high_res"]

    inputs = tf.keras.Input(shape=shapes_data["low_res"], dtype=tf.float32)
    x = data_transformer.get_last_frame(inputs)
    x = tf.keras.layers.Lambda(lambda x: resize_to_bins(x, [height_out, width_out], method), name="resize_to_bins")(x)
    outputs = _apply_gain(x, gain, data_transformer)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"Interpolation_{method}")


@gin.configurable
def IdentityModel(shapes_data, data_transformer: DataTransformer, gain=1.0):
    """
    Returns the most recent frame of the low-resolution input (times `gain`, see _apply_gain). Needs low- and
    high-resolution maps of the same shape (zero_padding = True).
    """

    if shapes_data["low_res"][:2] != shapes_data["high_res"][:2]:
        raise ValueError(
            "The 'Identity' model needs low- and high-resolution maps of the same shape. Set zero_padding = True."
        )

    inputs = tf.keras.Input(shape=shapes_data["low_res"], dtype=tf.float32)
    x = data_transformer.get_last_frame(inputs)
    outputs = _apply_gain(x, gain, data_transformer)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="Identity")


@gin.configurable
def UNet(shapes_data, base_filters=21, depth=3, kernel_size=3, softplus_output=False):
    """
    Plain convolutional U-Net. Each of the `depth` encoder levels has two (convolution + ReLU) layers followed by
    2x2 max-pooling, the number of filters doubles with each level. The decoder mirrors the encoder with
    transposed convolutions and skip connections, a final linear convolution maps to the output channels.
    Needs low- and high-resolution maps of the same shape (zero_padding = True).

    Args:
        shapes_data: dict with the shapes (range bins, Doppler bins, channels) of 'low_res' and 'high_res'.
        base_filters: number of filters of the first level.
        depth: number of down-/upsampling steps.
        kernel_size: kernel size of all convolutions except the transposed ones.
        softplus_output: whether to apply a softplus to the output to enforce non-negative values.
    """

    height, width, _ = shapes_data["low_res"]
    if shapes_data["low_res"][:2] != shapes_data["high_res"][:2]:
        raise ValueError(
            "The 'UNet' model needs low- and high-resolution maps of the same shape. Set zero_padding = True."
        )
    if height % 2**depth != 0 or width % 2**depth != 0:
        raise ValueError(f"Input size {(height, width)} must be divisible by 2^depth = {2**depth}.")

    def conv_block(x, filters):
        for _ in range(2):
            x = tf.keras.layers.Conv2D(filters, kernel_size, padding="same", activation="relu")(x)
        return x

    inputs = tf.keras.Input(shape=shapes_data["low_res"], dtype=tf.float32)

    # encoder
    x = inputs
    skips = []
    for level in range(depth):
        x = conv_block(x, base_filters * 2**level)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)

    # bottleneck
    x = conv_block(x, base_filters * 2**depth)

    # decoder
    for level in reversed(range(depth)):
        filters = base_filters * 2**level
        x = tf.keras.layers.Conv2DTranspose(filters, kernel_size=2, strides=2, padding="same")(x)
        x = tf.keras.layers.Concatenate()([x, skips[level]])
        x = conv_block(x, filters)

    outputs = tf.keras.layers.Conv2D(shapes_data["high_res"][2], kernel_size, padding="same")(x)
    if softplus_output:
        outputs = tf.keras.layers.Activation("softplus")(outputs)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="UNet")
