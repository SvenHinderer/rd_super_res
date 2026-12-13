import tensorflow as tf


def ln_clamped(tensor, epsilon=1e-12):
    """Natural logarithm, values below epsilon are set to epsilon."""
    return tf.math.log(tf.maximum(tensor, epsilon))


def log10_clamped(tensor, epsilon=1e-12):
    """Base-10 logarithm, values below epsilon are set to epsilon."""
    return tf.math.log(tf.maximum(tensor, epsilon)) / tf.math.log(10.0)
