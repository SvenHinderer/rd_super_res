"""
Measurement of the computational cost of a model: number of parameters, floating-point operations,
inference time and memory.
"""

import logging
import time

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

logger = logging.getLogger(__name__)


def count_flops(model, input_shape):
    """
    Number of floating-point operations of one forward pass for a single example, counted with the
    TensorFlow profiler. A multiply-accumulate operation counts as two operations.

    Returns None if the operations cannot be counted.
    """

    tf_logger = logging.getLogger("tensorflow")
    level = tf_logger.level
    tf_logger.setLevel(logging.ERROR)  # the profiler uses deprecated functions
    try:
        concrete_function = tf.function(lambda x: model(x, training=False)).get_concrete_function(
            tf.TensorSpec([1, *input_shape], tf.float32)
        )
        frozen_function = convert_variables_to_constants_v2(concrete_function)
        options = (
            tf.compat.v1.profiler.ProfileOptionBuilder(tf.compat.v1.profiler.ProfileOptionBuilder.float_operation())
            .with_empty_output()
            .build()
        )
        profile = tf.compat.v1.profiler.profile(
            graph=frozen_function.graph, run_meta=tf.compat.v1.RunMetadata(), cmd="scope", options=options
        )
        return int(profile.total_float_ops)
    except Exception as e:  # the profiler is not essential
        logger.warning(f"The floating-point operations could not be counted: {e}")
        return None
    finally:
        tf_logger.setLevel(level)


def measure_inference(model, inputs, num_warmup=20):
    """
    Measure the time of the forward pass for single examples (batch size 1), one after another.

    Args:
        model: the model
        inputs: list of model inputs (NumPy arrays, batch size 1), see EvalLoop.model_input. The
            pre-processing (FFTs, compression) is not timed.
        num_warmup: number of forward passes before the measurement starts

    Returns:
        dict with the mean, standard deviation and median of the time per example in ms, the number
        of examples, the peak GPU memory in MB of the inference (weights, activations; None without GPU)
        and the name of the device
    """

    @tf.function
    def forward(x):
        return model(x, training=False)

    gpus = tf.config.list_physical_devices("GPU")
    device = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU") if gpus else "CPU"

    for i in range(num_warmup):
        forward(inputs[i % len(inputs)]).numpy()

    # peak memory from here on: weights, inputs and activations. Memory a training in the same process left on the
    # GPU would be counted too (gc.collect() does not release it), so main.py evaluates in a new process.
    if gpus:
        tf.config.experimental.reset_memory_stats("GPU:0")

    times = []
    for x in inputs:
        t_start = time.perf_counter()
        forward(x).numpy()  # .numpy() waits until the result is available
        times.append(time.perf_counter() - t_start)

    peak_memory_mb = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20 if gpus else None
    times_ms = 1e3 * np.array(times)

    return {
        "latency_ms_mean": float(times_ms.mean()),
        "latency_ms_std": float(times_ms.std()),
        "latency_ms_median": float(np.median(times_ms)),
        "num_examples": len(times),
        "peak_memory_mb": peak_memory_mb,
        "device": device,
    }
