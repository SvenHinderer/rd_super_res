import tensorflow as tf

from models.baselines import IdentityModel, UNet, interpolation_upsampling
from models.classical import L1Extrapolation
from models.resnet import ResNet
from models.swinir_tensorflow import SwinIR

MODEL_NAMES = ["SwinIR+DualPath", "SwinIR+2DWin", "UNet", "ResNet", "Interpolation", "Identity", "L1"]
# models without trainable weights: they are only evaluated
NON_LEARNED_MODELS = ["Interpolation", "Identity", "L1"]


def choose_model(model_name: str, shapes_data, data_transformer, dataset_info=None) -> tf.keras.Model:
    """
    Create the model that generates super-resolution range-Doppler maps.

    Args:
        model_name: one of MODEL_NAMES.
            'SwinIR+DualPath': SwinIR with 1D windows along range and Doppler (DPSWIN).
            'SwinIR+2DWin':    SwinIR with 2D windows (2D SWIN).
            'UNet':            convolutional U-Net baseline.
            'ResNet':          ResNet as in the code of C. Jiang (models/resnet.py).
            'Interpolation':   non-learned baseline, interpolation of the low-resolution map.
            'Identity':        non-learned baseline, the (zero-padded) low-resolution map itself.
            'L1':              classical baseline, l1-regularized bandwidth extrapolation (models/classical.py).
            The parameters of the models are set with gin, see configs/config.gin.
        shapes_data: dict with the shapes of 'low_res' and 'high_res' examples (without batch dimension).
        data_transformer: the DataTransformer of the data pipeline.
        dataset_info: metadata of the dataset as returned by DatasetLoader.load_datasets (needed by 'L1').
    """

    if model_name == "SwinIR+DualPath":
        return SwinIR(dual_path=True, shapes_data=shapes_data)
    if model_name == "SwinIR+2DWin":
        return SwinIR(dual_path=False, shapes_data=shapes_data)
    if model_name == "UNet":
        return UNet(shapes_data)
    if model_name == "ResNet":
        return ResNet(shapes_data)
    if model_name == "Interpolation":
        return interpolation_upsampling(data_transformer=data_transformer)
    if model_name == "Identity":
        return IdentityModel(shapes_data=shapes_data, data_transformer=data_transformer)
    if model_name == "L1":
        return L1Extrapolation(data_transformer=data_transformer, dataset_info=dataset_info)

    raise ValueError(f"Model name '{model_name}' is not supported. Options: {MODEL_NAMES}")
