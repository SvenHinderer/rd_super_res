# Copyright 2023 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# source: https://github.com/tensorflow/models/blob/v2.15.0/official/vision/modeling/layers/nn_layers.py
# (class StochasticDepth only; changes: new docstring and comment, no get_config, no check for a rate of None)

import tensorflow as tf


class StochasticDepth(tf.keras.layers.Layer):
    """
    Stochastic depth (Huang et al., "Deep Networks with Stochastic Depth", ECCV 2016): in training, the input of
    each example is set to zero with probability stochastic_depth_drop_rate, otherwise divided by the keep
    probability. Used on the residual branches of the Swin transformer layers.
    """

    def __init__(self, stochastic_depth_drop_rate, **kwargs):
        super().__init__(**kwargs)
        self._drop_rate = stochastic_depth_drop_rate

    def call(self, inputs, training=None):
        if training is None:
            training = tf.keras.backend.learning_phase()
        if not training or self._drop_rate == 0:
            return inputs

        keep_prob = 1.0 - self._drop_rate
        batch_size = tf.shape(inputs)[0]
        # one value per example: 1 with probability keep_prob, else 0
        random_tensor = keep_prob + tf.random.uniform([batch_size] + [1] * (inputs.shape.rank - 1), dtype=inputs.dtype)
        binary_tensor = tf.floor(random_tensor)
        return tf.math.divide(inputs, keep_prob) * binary_tensor
