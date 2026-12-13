"""
SwinIR for range-Doppler maps. 2D SWIN uses 2D attention windows. DPSWIN uses separate 1D windows
along range and Doppler. In DPSWIN, attention can cross the periodic Doppler boundary, and paired
range and Doppler layers use the same stochastic depth rate.

Both variants use stochastic depth on residual branches and omit layer normalization after patch
embedding. We omit the convolutions before pixel shuffle. Window shifts and softplus output are optional.

Map shape is (batch, range bins, Doppler bins, channels). Window and shift sizes follow [range, Doppler].

Based on SwinIR (Liang et al., ICCV Workshops 2021) and Swin Transformer (Liu et al., ICCV 2021).
TensorFlow port of models/network_swinir.py from https://github.com/JingyunLiang/SwinIR, written by Ze Liu and
modified by Jingyun Liang. Copyright 2021 SwinIR Authors. Apache 2.0 (models/LICENSE-Apache-2.0.txt).
Window functions, attention and Swin blocks adapted from Rishit Dagli's Keras example (Apache 2.0):
https://keras.io/examples/vision/swin_transformers/ (https://github.com/keras-team/keras-io).
"""

import logging
import math

import gin
import numpy as np
import tensorflow as tf

from models.stochastic_depth import StochasticDepth as DropPath

logger = logging.getLogger(__name__)


class Mlp(tf.keras.layers.Layer):
    def __init__(self, hidden_features, out_features, drop):
        super().__init__()
        self.fc1 = tf.keras.layers.Dense(hidden_features)
        self.act = tf.keras.layers.Activation(tf.keras.activations.gelu)
        self.fc2 = tf.keras.layers.Dense(out_features)
        self.drop = tf.keras.layers.Dropout(drop)

    def call(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """(B, H, W, C) -> (B * number of windows, window_size[0], window_size[1], C)"""
    _, height, width, channels = x.shape
    x = tf.reshape(x, (-1, height // window_size[0], window_size[0], width // window_size[1], window_size[1], channels))
    x = tf.transpose(x, (0, 1, 3, 2, 4, 5))
    return tf.reshape(x, (-1, window_size[0], window_size[1], channels))


def window_reverse(windows, window_size, input_resolution, channels):
    """inverse of window_partition, back to (B, input_resolution[0], input_resolution[1], C)"""
    x = tf.reshape(
        windows,
        (
            -1,
            input_resolution[0] // window_size[0],
            input_resolution[1] // window_size[1],
            window_size[0],
            window_size[1],
            channels,
        ),
    )
    x = tf.transpose(x, (0, 1, 3, 2, 4, 5))
    return tf.reshape(x, (-1, input_resolution[0], input_resolution[1], channels))


class PatchExtract(tf.keras.layers.Layer):
    """(B, H, W, C) -> (B, number of patches, patch_size[0] * patch_size[1] * C), one token per patch"""

    def __init__(self, patch_size, original_size, **kwargs):
        super().__init__(**kwargs)
        if original_size[0] % patch_size[0] != 0 or original_size[1] % patch_size[1] != 0:
            raise Exception("Patch size incompatible! The image resolution must be divisible by the patch size.")
        self.patch_height = patch_size[0]
        self.patch_width = patch_size[1]

    def call(self, x):
        _, height, width, embed_dim = x.shape
        batch_size = tf.shape(x)[0]
        num_patches_height, num_patches_width = height // self.patch_height, width // self.patch_width
        x = tf.reshape(
            x, (batch_size, num_patches_height, self.patch_height, num_patches_width, self.patch_width, embed_dim)
        )
        x = tf.transpose(x, perm=[0, 1, 3, 2, 4, 5])
        return tf.reshape(
            x,
            (batch_size, num_patches_height * num_patches_width, self.patch_height * self.patch_width * embed_dim),
        )


class PatchReconstruct(tf.keras.layers.Layer):
    """inverse of PatchExtract, back to (B, original_size[0], original_size[1], C)"""

    def __init__(self, patch_size, original_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_height = patch_size[0]
        self.patch_width = patch_size[1]
        self.original_height = original_size[0]
        self.original_width = original_size[1]

    def call(self, x):
        batch_size = tf.shape(x)[0]
        num_patches_height = self.original_height // self.patch_height
        num_patches_width = self.original_width // self.patch_width
        embed_dim = x.shape[2] // (self.patch_height * self.patch_width)
        x = tf.reshape(
            x, (batch_size, num_patches_height, num_patches_width, self.patch_height, self.patch_width, embed_dim)
        )
        x = tf.transpose(x, perm=[0, 1, 3, 2, 4, 5])
        return tf.reshape(x, (batch_size, self.original_height, self.original_width, embed_dim))


class WindowAttention(tf.keras.layers.Layer):
    """Multi-head self-attention within each window, with a learned relative position bias (Swin transformer)."""

    def __init__(self, dim, window_size, num_heads, qkv_bias, dropout_rate, **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = tf.keras.layers.Dense(num_heads * head_dim * 3, use_bias=qkv_bias)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.proj = tf.keras.layers.Dense(dim)

        # one bias per head for each of the (2 W_0 - 1) (2 W_1 - 1) relative positions within a window, and the
        # index into this table for each pair of window elements
        self.relative_position_bias_table = self.add_weight(
            name="relative_position_bias_table",
            shape=((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads),
            initializer=tf.keras.initializers.Zeros(),
            trainable=True,
        )
        coords = np.stack(np.meshgrid(np.arange(window_size[0]), np.arange(window_size[1]), indexing="ij"))
        coords_flatten = coords.reshape(2, -1)
        relative_coords = (coords_flatten[:, :, None] - coords_flatten[:, None, :]).transpose([1, 2, 0])
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        self.relative_position_index = tf.constant(value=relative_coords.sum(-1), dtype=tf.int32)

    def call(self, x, mask=None):
        """x: (B * number of windows, size = elements per window, C); mask: (number of windows, size, size)"""
        _, size, channels = x.shape
        head_dim = channels // self.num_heads
        qkv = tf.reshape(self.qkv(x), (-1, size, 3, self.num_heads, head_dim))
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        k = tf.transpose(k, (0, 1, 3, 2))
        attn = q @ k

        bias = tf.gather(self.relative_position_bias_table, tf.reshape(self.relative_position_index, (-1,)), axis=0)
        bias = tf.transpose(tf.reshape(bias, (size, size, -1)), (2, 0, 1))
        attn = attn + tf.expand_dims(bias, axis=0)

        if mask is not None:
            num_windows = mask.shape[0]
            mask = tf.expand_dims(tf.expand_dims(mask, axis=1), axis=0)
            attn = tf.reshape(attn, (-1, num_windows, self.num_heads, size, size)) + mask
            attn = tf.reshape(attn, (-1, self.num_heads, size, size))
        attn = tf.keras.activations.softmax(attn, axis=-1)
        attn = self.dropout(attn)

        x = attn @ v
        x = tf.transpose(x, (0, 2, 1, 3))
        x = tf.reshape(x, (-1, size, self.num_heads * head_dim))
        x = self.proj(x)
        x = self.dropout(x)
        return x


class SwinTransformerBlock(tf.keras.layers.Layer):
    """
    Swin transformer layer: (shifted) window attention and MLP, each with layer normalization before and a residual
    connection. Input and output are (B, number of patches, C), the patches form a grid of `input_resolution`.
    """

    def __init__(
        self, dim, input_resolution, num_heads, window_size, shift_size, mlp_ratio, qkv_bias, dropout_rate, drop_path
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size

        # windows at least as large as the grid are clipped to it, without shift along that axis
        if self.input_resolution[0] <= self.window_size[0]:
            self.shift_size[0] = 0
            self.window_size[0] = self.input_resolution[0]
        if self.input_resolution[1] <= self.window_size[1]:
            self.shift_size[1] = 0
            self.window_size[1] = self.input_resolution[1]

        if not (0 <= self.shift_size[0] < self.window_size[0]) or not (0 <= self.shift_size[1] < self.window_size[1]):
            raise Exception("Shift size must be non-negative and smaller than window size!")
        if self.input_resolution[0] % self.window_size[0] != 0 or self.input_resolution[1] % self.window_size[1] != 0:
            raise Exception("Window size incompatible! The number of patches must be divisible by the window size.")

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attn = WindowAttention(
            dim, window_size=self.window_size, num_heads=num_heads, qkv_bias=qkv_bias, dropout_rate=dropout_rate
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.mlp = Mlp(int(dim * mlp_ratio), dim, dropout_rate)

        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            self.attn_mask = tf.constant(self.calculate_mask(self.input_resolution))
        else:
            self.attn_mask = None

    def calculate_mask(self, x_size):
        """
        Attention mask for shifted windows. After the cyclic shift, the windows at the border contain
        bins from opposite edges of the map. The mask prevents attention between them.

        Exception: for 1D Doppler windows no mask is used, i.e. bins at +v_max and -v_max can attend
        to each other. The Doppler axis is periodic, so these bins are neighbors.
        """

        def axis_slices(window_size, shift_size):
            if shift_size == 0:  # no regions to separate along this axis
                return (slice(None),)
            return (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))

        height, width = x_size
        h_slices = axis_slices(self.window_size[0], self.shift_size[0])
        if self.window_size[0] == 1:
            w_slices = (slice(None),)
        else:
            w_slices = axis_slices(self.window_size[1], self.shift_size[1])
        # label the regions, then mask the pairs of window elements with different labels
        mask_array = np.zeros((1, height, width, 1))
        count = 0
        for h in h_slices:
            for w in w_slices:
                mask_array[:, h, w, :] = count
                count += 1
        mask_array = tf.convert_to_tensor(mask_array, dtype=tf.float32)

        mask_windows = window_partition(mask_array, self.window_size)
        mask_windows = tf.reshape(mask_windows, [-1, self.window_size[0] * self.window_size[1]])
        attn_mask = tf.expand_dims(mask_windows, axis=1) - tf.expand_dims(mask_windows, axis=2)
        attn_mask = tf.where(attn_mask != 0, -100.0, attn_mask)
        return tf.where(attn_mask == 0, 0.0, attn_mask)

    def call(self, x):
        channels = x.shape[2]
        x_skip = x
        x = self.norm1(x)
        x = tf.reshape(x, (-1, self.input_resolution[0], self.input_resolution[1], channels))

        # cyclic shift
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            shifted_x = tf.roll(x, shift=[-self.shift_size[0], -self.shift_size[1]], axis=[1, 2])
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = tf.reshape(x_windows, (-1, self.window_size[0] * self.window_size[1], channels))
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        attn_windows = tf.reshape(attn_windows, (-1, self.window_size[0], self.window_size[1], channels))
        shifted_x = window_reverse(attn_windows, self.window_size, self.input_resolution, channels)

        # reverse cyclic shift
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            x = tf.roll(shifted_x, shift=[self.shift_size[0], self.shift_size[1]], axis=[1, 2])
        else:
            x = shifted_x

        x = tf.reshape(x, (-1, self.input_resolution[0] * self.input_resolution[1], channels))
        x = self.drop_path(x)
        x = x_skip + x
        x_skip = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.drop_path(x)
        x = x_skip + x
        return x


class BasicLayer(tf.keras.layers.Layer):
    """
    Swin transformer layers of one RSTB, between the extraction of patches and the reconstruction of the map.
    Without dual path, every second layer uses windows shifted by half the window size. With dual path, the first
    half of the layers has 1D range windows [W_0, 1], the second half 1D Doppler windows [1, W_1], each half with
    every second layer shifted.
    """

    def __init__(
        self,
        dual_path,
        dim,
        depth,
        patches_resolution,
        patch_size,
        inputs_shape,
        mlp_ratio,
        qkv_bias,
        dropout_rate,
        drop_path,
        num_heads,
        window_size,
        shift_windows,
    ):
        super().__init__()

        if isinstance(window_size, int):
            window_size = [window_size, window_size]

        if dual_path and depth % 2 != 0:
            logger.warning(
                "Dual-path transformer with an odd number of Swin transformer layers: the range axis has one layer "
                "less than the Doppler axis."
            )

        self.blocks = tf.keras.models.Sequential()
        self.blocks.add(PatchExtract(patch_size, (inputs_shape[1], inputs_shape[2])))
        for i in range(depth):
            if dual_path:
                # both halves use every second rate of the RSTB: drop_path[0], drop_path[2], ...
                if i < depth // 2:
                    window_size_i = [window_size[0], 1]
                    shift_size_i = [0, 0] if (i % 2 == 0) else [window_size_i[0] // 2, 0]
                    drop_path_i = drop_path[2 * i]
                else:
                    window_size_i = [1, window_size[1]]
                    shift_size_i = [0, 0] if (i % 2 == 0) else [0, window_size_i[1] // 2]
                    drop_path_i = drop_path[2 * (i - depth // 2)]
            else:
                window_size_i = window_size
                shift_size_i = [0, 0] if (i % 2 == 0) else [window_size_i[0] // 2, window_size_i[1] // 2]
                drop_path_i = drop_path[i]

            if not shift_windows:
                shift_size_i = [0, 0]

            self.blocks.add(
                SwinTransformerBlock(
                    dim=dim * patch_size[0] * patch_size[1],
                    input_resolution=patches_resolution,
                    num_heads=num_heads,
                    window_size=window_size_i,
                    shift_size=shift_size_i,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    dropout_rate=dropout_rate,
                    drop_path=drop_path_i,
                )
            )
        self.blocks.add(PatchReconstruct(patch_size, (inputs_shape[1], inputs_shape[2])))

    def call(self, x):
        return self.blocks(x)


class RSTB(tf.keras.layers.Layer):
    """Residual Swin Transformer Block: Swin transformer layers, a convolution and a residual connection."""

    def __init__(
        self,
        dual_path,
        dim,
        depth,
        patches_resolution,
        patch_size,
        swin_inputs_shape,
        mlp_ratio,
        qkv_bias,
        dropout_rate,
        drop_path,
        num_heads,
        window_size,
        kernel_size,
        shift_windows,
    ):
        super().__init__()
        self.residual_group = BasicLayer(
            dual_path,
            dim,
            depth,
            patches_resolution,
            patch_size,
            swin_inputs_shape,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            dropout_rate=dropout_rate,
            drop_path=drop_path,
            num_heads=num_heads,
            window_size=window_size,
            shift_windows=shift_windows,
        )
        self.conv = tf.keras.layers.Conv2D(dim, kernel_size=kernel_size, strides=1, padding="same")

    def call(self, x):
        return self.conv(self.residual_group(x)) + x


@gin.configurable
class SwinIR(tf.keras.Model):
    def __init__(
        self,
        dual_path,
        shapes_data,
        upsampling_type,
        embed_dim,
        depths,
        patch_size=(2, 2),
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout_rate=0.03,
        drop_path_rate=0.1,
        num_heads=2,
        kernel_size=3,
        upsampling_ratio=2,
        window_size=7,
        softplus_output=False,
        shift_windows=True,
    ):
        """
        SwinIR-like model for range-Doppler maps: shallow features (convolution), deep features (RSTBs, layer
        normalization, convolution, plus the shallow features), optional pixel shuffle, output convolution.

        Args:
            dual_path: True: 1D windows along range and Doppler (DPSWIN). In each RSTB, the first half of the
                Swin transformer layers uses range windows, the second half Doppler windows.
                False: 2D windows (2D SWIN).
            shapes_data: dict with the shapes (range bins, Doppler bins, channels) of 'low_res' and 'high_res'.
            upsampling_type: 'no_upsampling' (for zero-padded input) or 'shuffle' (pixel shuffle by
                upsampling_ratio, a power of 2, along both axes).
            embed_dim: number of feature channels C.
            depths: number of Swin transformer layers per RSTB, e.g. [4, 4] for two RSTBs with four layers each.
            patch_size: patch size (range, Doppler); (1, 1) means one token per range-Doppler bin.
            mlp_ratio: hidden size of the MLP in each Swin transformer layer relative to embed_dim.
            drop_path_rate: stochastic depth. Each Swin transformer layer gets one rate from
                np.linspace(0, drop_path_rate, number of layers), so the rate grows with the depth of the layer.
                2D SWIN: every layer uses its own rate.
                DPSWIN: the range half and the Doppler half of an RSTB use the same rates, which are every
                second rate of that RSTB. Example with depths [4, 4] and 0.1 (R0): the first RSTB has the rates
                0, 0.029, 0, 0.029 and the second one 0.057, 0.086, 0.057, 0.086 (range, range, Doppler,
                Doppler), so the largest rate is 0.086 and not 0.1.
            window_size: attention window size W (int or [W_range, W_doppler]). Windows that are at least as
                large as the map along an axis are clipped to the map size and are not shifted along that axis.
            softplus_output: whether to apply a softplus to the output to enforce non-negative values.
            shift_windows: whether every second Swin transformer layer of an axis uses windows that are
                shifted by half the window size. False: all layers use the same, non-shifted windows.
        """

        super().__init__()

        shape_input = shapes_data["low_res"]
        shape_output = shapes_data["high_res"]
        self.softplus_output = softplus_output

        # 1. shallow feature extraction
        self.conv_first = tf.keras.layers.Conv2D(embed_dim, kernel_size=kernel_size, strides=1, padding="same")

        # 2. deep feature extraction
        self.conv_after_body = tf.keras.layers.Conv2D(embed_dim, kernel_size=kernel_size, strides=1, padding="same")
        self.pos_drop = tf.keras.layers.Dropout(rate=dropout_rate)
        dpr = [x.item() for x in np.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth rate of each layer
        self.norm = tf.keras.layers.LayerNormalization(axis=-1)

        patches_resolution = (shape_input[0] // patch_size[0], shape_input[1] // patch_size[1])
        swin_inputs_shape = (None, shape_input[0], shape_input[1], embed_dim)
        self.RSTB_layers = tf.keras.models.Sequential()
        for i_layer, depth in enumerate(depths):
            self.RSTB_layers.add(
                RSTB(
                    dual_path=dual_path,
                    dim=embed_dim,
                    depth=depth,
                    patches_resolution=patches_resolution,
                    patch_size=patch_size,
                    swin_inputs_shape=swin_inputs_shape,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    dropout_rate=dropout_rate,
                    drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                    num_heads=num_heads,
                    window_size=window_size,
                    kernel_size=kernel_size,
                    shift_windows=shift_windows,
                )
            )

        # 3. reconstruction of the high-resolution map
        if upsampling_type not in ["shuffle", "no_upsampling"]:
            raise Exception(f"Upsampling type {upsampling_type} is not supported!")
        self.do_upsampling = upsampling_type == "shuffle"
        if self.do_upsampling:
            shape_ok = (
                np.round(shape_output[0] / shape_input[0]) == upsampling_ratio
                and shape_output[1] / shape_input[1] == upsampling_ratio
            )
        else:
            shape_ok = shape_output[:2] == shape_input[:2]
        if not shape_ok:
            raise Exception(f"Upsampling type '{upsampling_type}' is not compatible with input shape {shape_input}!")

        if self.do_upsampling:
            if (upsampling_ratio & (upsampling_ratio - 1)) != 0:
                raise ValueError(f"upsampling_ratio {upsampling_ratio} is not supported, only powers of 2.")
            # pixel shuffle in steps of 2: each step doubles both axes and divides the channels by 4
            self.upsample = tf.keras.Sequential()
            for _ in range(int(math.log2(upsampling_ratio))):
                self.upsample.add(
                    tf.keras.layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2, data_format="NHWC"))
                )

        self.conv_last = tf.keras.layers.Conv2D(
            filters=shape_output[2], kernel_size=kernel_size, strides=1, padding="same"
        )

    def call(self, x):
        x = self.conv_first(x)
        features = self.norm(self.RSTB_layers(self.pos_drop(x)))
        x = self.conv_after_body(features) + x
        if self.do_upsampling:
            x = self.upsample(x)
        x = self.conv_last(x)

        if self.softplus_output:
            x = tf.keras.activations.softplus(x)

        return x
