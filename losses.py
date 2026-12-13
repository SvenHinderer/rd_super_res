"""
Losses for training and metrics for evaluation.

All losses and metrics return one value per example. They are created by name, see `loss_types` at the end of
this file, and combined with a LossWrapper.

Notation in the comments: a = magnitudes of the high-resolution map (ground truth), b = magnitudes of the
super-resolved map, <.> = mean over all range-Doppler bins of an example. The LossWrapper removes the range bins
below the minimum range (coupling between the transmit and receive antennas) before all losses and metrics, so "all
bins" are the bins from the minimum range on, and the CFAR of the CFAR losses and metrics runs on the map
without the shorter ranges.
"""

from functools import partial

import gin
import tensorflow as tf

import utils.helpers as hlp
from cfar import get_ca_cfar_fn
from evaluation.visualization import resolution_calculation
from utils.data_transform import DataTransformer
from utils.range_doppler import first_evaluated_row


@gin.configurable
class LossWrapper:
    def __init__(
        self,
        loss_names,
        loss_weights,
        transform_data_back,
        data_transformer: DataTransformer,
        min_range_m=None,
    ):
        """
        A list of losses and their weighted sum.

        Args:
            loss_names: list of names, see `loss_types` at the end of this file.
            loss_weights: list with the weight of each loss in the sum. Losses with weight 0 do not contribute
                to the sum, they are additional metrics.
            transform_data_back: list of bools. False: the loss is computed between the model output and the
                compressed magnitudes of the ground truth, i.e. in the domain the model works in.
                True: the compression is undone first, i.e. the loss is computed on linear-scale magnitudes.
            data_transformer: DataTransformer of the data pipeline.
            min_range_m: the range bins below this range (the coupling between the transmit and receive antennas) are
                removed from both maps before all losses and metrics. None: all range bins.
        """
        if not len(loss_names) == len(loss_weights) == len(transform_data_back):
            raise ValueError(
                "The lists 'loss_names', 'loss_weights' and 'transform_data_back' must have the same length!"
            )
        for name in loss_names:
            if name not in loss_types:
                raise NotImplementedError(f"There is no implementation for loss '{name}'! Options: {list(loss_types)}")
        self._loss_objs = [loss_types[name](back) for name, back in zip(loss_names, transform_data_back)]

        # The keys identify the losses in all outputs. Losses that are computed on the compressed data (the
        # domain the model works in) are marked with the suffix "_compressed".
        self.keys = [name if back else f"{name}_compressed" for name, back in zip(loss_names, transform_data_back)]
        if len(set(self.keys)) != len(self.keys):
            raise ValueError(f"The losses must be unique, but are {self.keys}!")

        self.weights = [float(weight) for weight in loss_weights]
        self._transform_back = list(transform_data_back)
        self.data_transformer = data_transformer
        self.first_row = first_evaluated_row(min_range_m, resolution_calculation()[0])

    def per_example_losses(self, y_true_cplx, y_pred_comp):
        """
        Args:
            y_true_cplx: complex high-resolution range-Doppler maps (batch, range bins, Doppler bins, 1)
            y_pred_comp: output of the model

        Returns:
            list with one tensor of shape (batch,) for each loss, in the order of self.keys
        """
        if self.first_row:  # minimum range: only the range bins from self.first_row on
            y_true_cplx = y_true_cplx[:, self.first_row :]
            y_pred_comp = y_pred_comp[:, self.first_row :]

        if any(self._transform_back):
            y_true = tf.abs(y_true_cplx)
            y_pred = self.data_transformer.backward(y_pred_comp)
        if not all(self._transform_back):
            y_true_comp = self.data_transformer.forward(y_true_cplx)

        return [
            loss_obj.compute_loss(y_true, y_pred) if back else loss_obj.compute_loss(y_true_comp, y_pred_comp)
            for loss_obj, back in zip(self._loss_objs, self._transform_back)
        ]

    def weighted_sum(self, losses):
        """Weighted sum of the losses returned by per_example_losses, shape (batch,)."""
        return tf.add_n([weight * loss for weight, loss in zip(self.weights, losses)])


class BaseLoss:
    """
    Loss or metric: compute_loss(y_true, y_pred) returns one value per example, shape (batch,). If
    `linear_scale_only`, it is only defined on linear-scale magnitudes (transform_data_back = True).
    """

    linear_scale_only = True

    def __init__(self, transformed_back):
        if self.linear_scale_only and not transformed_back:
            raise ValueError(
                f"The loss {type(self).__name__} is only defined on linear-scale magnitudes, it needs "
                f"transform_data_back = True!"
            )

    def compute_loss(self, y_true, y_pred):
        raise NotImplementedError


def _weighted_lsd(y_true, y_pred, exponent_power_law):
    """sqrt(<W * (log10(a) - log10(b))^2>) with the weights W = ((a + b) / 2)^exponent_power_law"""
    squared_log_diff = tf.square(hlp.log10_clamped(y_true) - hlp.log10_clamped(y_pred))
    weights = tf.pow(0.5 * (y_true + y_pred), exponent_power_law)
    return tf.math.sqrt(tf.reduce_mean(weights * squared_log_diff, axis=[1, 2, 3]))


# ======================================================================================================
# Losses for training
# ======================================================================================================


class RmseLoss(BaseLoss):
    """sqrt(<(y_true - y_pred)^2>) of the maps as they are given, e.g. of the compressed magnitudes"""

    linear_scale_only = False

    def compute_loss(self, y_true, y_pred):
        return tf.math.sqrt(tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2, 3]))


class LsdLoss(BaseLoss):
    """
    Log-spectral distance sqrt(<(log10(a) - log10(b))^2>) of the magnitudes, used as training loss and as
    metric. The base-10 logarithm is used without the factor 20, values in dB are 20 times larger.
    """

    def compute_loss(self, y_true, y_pred):
        squared_log_diff = tf.square(hlp.log10_clamped(y_true) - hlp.log10_clamped(y_pred))
        return tf.math.sqrt(tf.reduce_mean(squared_log_diff, axis=[1, 2, 3]))


@gin.configurable
class WeightedLsdLoss(BaseLoss):
    """Weighted log-spectral distance, see _weighted_lsd."""

    def __init__(self, transformed_back, exponent_power_law=0.3):
        super().__init__(transformed_back)
        if not 0 < exponent_power_law < 1:
            raise ValueError("Exponent must be between 0 and 1!")
        self._exponent_power_law = float(exponent_power_law)

    def compute_loss(self, y_true, y_pred):
        return _weighted_lsd(y_true, y_pred, self._exponent_power_law)


@gin.configurable
class CaCfarLoss(BaseLoss):
    """Difference between the soft CA-CFAR masks (see cfar.py) of the high-resolution and the super-resolved map."""

    def __init__(
        self,
        transformed_back,
        guard_cells=(1, 1),
        training_cells=(3, 3),
        rate_fa=1e-3,
        k_sigmoid=10.0,
        variant=3,
        loss_type="bce",
        omit_sigmoid=False,
        pos_weight=None,
    ):
        """
        Args:
            guard_cells, training_cells, rate_fa, k_sigmoid, variant: CA-CFAR and soft mask, see cfar.get_ca_cfar_fn
            loss_type: how the masks m (high-res.) and m_sr (super-res.) are compared: 'bce': binary cross entropy
                with the label m, 'mse', or 'kl_div': Kullback-Leibler divergence between the masks, each
                normalized to sum 1
            omit_sigmoid: compare the arguments of the sigmoid instead of the masks (only 'mse')
            pos_weight: class balancing for 'bce'. The two classes are the hard CA-CFAR decisions of the
                high-resolution map: target (H1: P > T, i.e. m > 0.5) and no target (H0). The cross entropy of
                the bins of H1 is weighted with pos_weight, that of the bins of H0 with 1, and the sum is divided
                by the sum of the weights, so that the scale of the loss does not depend on pos_weight.
                None: no weighting. 'balanced': pos_weight = (bins of H0) / (bins of H1) of each map, so that
                both classes have the same total weight. The labels stay the soft masks m: the loss is minimal
                for m_sr = m, whatever the weights.
        """
        super().__init__(transformed_back)

        if loss_type not in ["bce", "mse", "kl_div"]:
            raise ValueError(f"Loss type {loss_type} not allowed!")
        if omit_sigmoid and loss_type != "mse":
            raise ValueError("The sigmoid can only be omitted for loss type 'mse'!")
        if pos_weight is not None and loss_type != "bce":
            raise ValueError("pos_weight is only available for loss type 'bce'!")
        if not (pos_weight is None or pos_weight == "balanced" or pos_weight > 0):
            raise ValueError("pos_weight must be None, 'balanced' or a positive number!")
        self._loss_type = loss_type
        self._pos_weight = pos_weight

        if loss_type == "bce":
            self._bce_loss_object = tf.keras.losses.BinaryCrossentropy(
                from_logits=True, reduction=tf.keras.losses.Reduction.NONE
            )
        cfar_args = (guard_cells, training_cells, rate_fa, k_sigmoid, variant)
        self._ca_cfar_fn_true = get_ca_cfar_fn("soft", *cfar_args, logits=omit_sigmoid)
        # 'bce' takes the mask of the super-resolved map as logits
        self._ca_cfar_fn_pred = get_ca_cfar_fn("soft", *cfar_args, logits=omit_sigmoid or loss_type == "bce")

    def compute_loss(self, y_true, y_pred):
        mask_true = self._ca_cfar_fn_true(y_true)
        mask_pred = self._ca_cfar_fn_pred(y_pred)

        if self._loss_type == "bce":
            bce_loss = self._bce_loss_object(mask_true, mask_pred)  # (batch, range bins, Doppler bins)
            if self._pos_weight is None:
                return tf.reduce_mean(bce_loss, axis=[1, 2])
            # class-balanced: the bins of H1 (hard CA-CFAR decision of the high-res. map) get the weight pos_weight
            target = tf.cast(mask_true[..., 0] > 0.5, tf.float32)  # sigmoid > 0.5: P > T
            if self._pos_weight == "balanced":
                pos_weight = tf.math.divide_no_nan(
                    tf.reduce_sum(1.0 - target, axis=[1, 2], keepdims=True),
                    tf.reduce_sum(target, axis=[1, 2], keepdims=True),
                )
            else:
                pos_weight = float(self._pos_weight)
            weights = pos_weight * target + (1.0 - target)
            return tf.math.divide_no_nan(
                tf.reduce_sum(weights * bce_loss, axis=[1, 2]), tf.reduce_sum(weights, axis=[1, 2])
            )

        if self._loss_type == "mse":
            return tf.reduce_mean(tf.square(mask_true - mask_pred), axis=[1, 2, 3])

        # 'kl_div'
        epsilon = 1e-8
        p = tf.math.divide_no_nan(mask_true, tf.reduce_sum(mask_true, axis=[1, 2, 3], keepdims=True))
        q = tf.math.divide_no_nan(mask_pred, tf.reduce_sum(mask_pred, axis=[1, 2, 3], keepdims=True))
        log_ratio = hlp.ln_clamped(p, epsilon) - hlp.ln_clamped(q, epsilon)
        return tf.reduce_sum(p * log_ratio, axis=[1, 2, 3])


# ======================================================================================================
# Metrics for evaluation, all defined on linear-scale magnitudes
# ======================================================================================================


class RmseMetric(BaseLoss):
    """sqrt(<(a - b)^2>). Depends on the scaling of the data (ADC, gains, FFT normalization)."""

    def compute_loss(self, y_true, y_pred):
        return tf.math.sqrt(tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2, 3]))


class NmseDb(BaseLoss):
    """
    Normalized mean squared error in dB: 10 log10(<(a - b)^2> / <a^2>).
    The reconstruction signal-to-noise ratio is the negative of this value.
    """

    def compute_loss(self, y_true, y_pred):
        signal = tf.reduce_mean(tf.square(y_true), axis=[1, 2, 3])
        noise = tf.reduce_mean(tf.square(y_pred - y_true), axis=[1, 2, 3])
        return 10.0 * (hlp.log10_clamped(noise) - hlp.log10_clamped(signal))


@gin.configurable
class WeightedLsdMetric(BaseLoss):
    """
    Weighted log-spectral distance (see _weighted_lsd) with its own exponent, so that the metric does not depend
    on the settings of the training loss WeightedLsdLoss.
    """

    def __init__(self, transformed_back, exponent_power_law=0.3):
        super().__init__(transformed_back)
        self._exponent_power_law = float(exponent_power_law)

    def compute_loss(self, y_true, y_pred):
        return _weighted_lsd(y_true, y_pred, self._exponent_power_law)


class LevelOffsetDb(BaseLoss):
    """Mean level of the super-resolved map relative to the high-resolution map in dB: <20 log10(b / a)>."""

    def compute_loss(self, y_true, y_pred):
        return 20.0 * tf.reduce_mean(hlp.log10_clamped(y_pred) - hlp.log10_clamped(y_true), axis=[1, 2, 3])


@gin.configurable
class CfarIou(BaseLoss):
    """
    Intersection over union (Jaccard index) of the CA-CFAR detections (hard masks) of the high-resolution and
    the super-resolved map.
    """

    def __init__(self, transformed_back, rate_fa, guard_cells=(2, 2), training_cells=(5, 5)):
        super().__init__(transformed_back)
        self._ca_cfar_fn = get_ca_cfar_fn("hard", guard_cells, training_cells, rate_fa, bool_hard_mask=True)

    def compute_loss(self, y_true, y_pred):
        mask_y_true = self._ca_cfar_fn(y_true)
        mask_y_pred = self._ca_cfar_fn(y_pred)
        intersection = tf.math.count_nonzero(tf.logical_and(mask_y_true, mask_y_pred), axis=[1, 2, 3])
        union = tf.math.count_nonzero(tf.logical_or(mask_y_true, mask_y_pred), axis=[1, 2, 3])
        return tf.math.divide_no_nan(tf.cast(intersection, tf.float32), tf.cast(union, tf.float32))


loss_types = {
    # losses for training
    "rmse": RmseLoss,
    "lsd": LsdLoss,  # also used as metric
    "weighted_lsd": WeightedLsdLoss,
    "ca_cfar": CaCfarLoss,
    # metrics for evaluation
    "rmse_lin": RmseMetric,
    "nmse_db": NmseDb,
    "wlsd": WeightedLsdMetric,
    "level_offset_db": LevelOffsetDb,
    "iou_pfa_1e-2": partial(CfarIou, rate_fa=1e-2),
    "iou_pfa_1e-3": partial(CfarIou, rate_fa=1e-3),
}
