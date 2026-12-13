"""
Adapted from C. Jiang's ResNet (PhD thesis, University of Stuttgart, 2025),
based on github.com/xhujoy/CycleGAN-tensorflow (Johnson et al., ECCV 2016):

    7x7 conv -> 2 downsampling layers -> `num_blocks` residual blocks -> 2 upsampling layers -> 7x7 conv

Jiang's model uses 9 residual blocks, instance normalization and a tanh output.
In `configs/config.gin`, we use 11 blocks to match the parameter count of R0 more closely.
We disable instance normalization to preserve the absolute signal level and use a linear
output because log10 magnitudes can fall outside [-1, 1].
"""

import gin
import tensorflow as tf


class InstanceNormalization(tf.keras.layers.Layer):
    """Instance normalization with learned scale and offset per channel (ops.instance_norm of CycleGAN-tensorflow)."""

    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.scale = self.add_weight(
            name="scale", shape=(channels,), initializer=tf.keras.initializers.RandomNormal(1.0, 0.02)
        )
        self.offset = self.add_weight(name="offset", shape=(channels,), initializer="zeros")

    def call(self, x):
        mean, variance = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        return self.scale * (x - mean) * tf.math.rsqrt(variance + self.epsilon) + self.offset


def _reflect_pad(x, p):
    return tf.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], mode="REFLECT")


@gin.configurable
def ResNet(shapes_data, filters=16, num_blocks=9, output_activation=None, instance_norm=True):
    """
    Args:
        shapes_data: dict with the shapes (range bins, Doppler bins, channels) of 'low_res' and 'high_res'. Both maps
            must have the same size (zero_padding = True) that is divisible by 4.
        filters: filters F of the first convolution (`--ngf`), the residual blocks have 4 F filters.
        num_blocks: number of residual blocks (9 in Jiang's implementation).
        output_activation: None (linear, default) or 'tanh' (as in Jiang's implementation).
        instance_norm: Enable instance normalization and omit convolution biases. Set to False
            to use biases and Glorot uniform initialization without normalization.
    """
    height, width, _ = shapes_data["low_res"]
    if shapes_data["low_res"][:2] != shapes_data["high_res"][:2]:
        raise ValueError(
            "The 'ResNet' model needs low- and high-resolution maps of the same shape. Set zero_padding = True."
        )
    if height % 4 != 0 or width % 4 != 0:
        raise ValueError(f"Input size {(height, width)} must be divisible by 4.")

    def conv(k, kernel_size, strides=1, padding="valid", transpose=False):
        layer = tf.keras.layers.Conv2DTranspose if transpose else tf.keras.layers.Conv2D
        if not instance_norm:
            return layer(k, kernel_size, strides=strides, padding=padding)
        # Use a fresh initializer for each layer. Reusing an unseeded initializer repeats its values.
        initializer = tf.keras.initializers.TruncatedNormal(stddev=0.02)
        return layer(k, kernel_size, strides=strides, padding=padding, use_bias=False, kernel_initializer=initializer)

    def norm(x):
        return InstanceNormalization()(x) if instance_norm else x

    def norm_relu(x):
        return tf.keras.layers.ReLU()(norm(x))

    inputs = tf.keras.Input(shape=shapes_data["low_res"], dtype=tf.float32)
    x = norm_relu(conv(filters, 7)(_reflect_pad(inputs, 3)))
    x = norm_relu(conv(2 * filters, 3, strides=2, padding="same")(x))
    x = norm_relu(conv(4 * filters, 3, strides=2, padding="same")(x))
    for _ in range(num_blocks):
        y = norm_relu(conv(4 * filters, 3)(_reflect_pad(x, 1)))
        y = norm(conv(4 * filters, 3)(_reflect_pad(y, 1)))
        x = tf.keras.layers.Add()([x, y])
    for k in (2 * filters, filters):
        x = norm_relu(conv(k, 3, strides=2, padding="same", transpose=True)(x))
    outputs = conv(shapes_data["high_res"][2], 7)(_reflect_pad(x, 3))
    if output_activation is not None:
        outputs = tf.keras.layers.Activation(output_activation)(outputs)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="ResNet")
