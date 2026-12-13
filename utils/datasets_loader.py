import json
import logging
import os

import gin
import tensorflow as tf

from utils.data_transform import DataTransformer
from utils.range_doppler import rD_processing

logger = logging.getLogger(__name__)


@gin.configurable
class DatasetLoader:
    """
    Loads the TFRecord files written by the DatasetCreator and computes the complex range-Doppler
    maps on the fly. All datasets yield batches of tuples (low_res, high_res, info):
        low_res:  complex, (batch, range bins, Doppler bins, num_input_frames)
        high_res: complex, (batch, range bins, Doppler bins, 1)
        info:     dict with
                    'index':    position of the example in its TFRecord file
                    'location': index of the recording location, see 'locations' in metadata.json
    """

    def __init__(self, tfrecord_folder):
        self.tfrecord_folder = tfrecord_folder
        self._num_input_frames = None  # None: use all stored low-resolution frames
        self._crop_low_res = None  # None or ((chirps before, after), (samples before, after)) to cut off
        self._ds_info = {
            "low_resolution": tf.io.FixedLenFeature([], tf.string),
            "low_resolution_shape": tf.io.FixedLenFeature([3], tf.int64),
            "high_resolution": tf.io.FixedLenFeature([], tf.string),
            "high_resolution_shape": tf.io.FixedLenFeature([3], tf.int64),
            "location": tf.io.FixedLenFeature([], tf.int64, default_value=-1),
        }

    def _parse_example(self, index, example_string):
        feature_dict = tf.io.parse_single_example(example_string, self._ds_info)

        low_resolution = tf.io.parse_tensor(feature_dict["low_resolution"], tf.float32)
        low_resolution = tf.reshape(low_resolution, feature_dict["low_resolution_shape"])
        if self._num_input_frames is not None:
            low_resolution = low_resolution[-self._num_input_frames :]  # the most recent frames
        if self._crop_low_res is not None:
            # higher super-resolution factor than the stored one: keep fewer chirps and samples
            (chirps_before, chirps_after), (samples_before, samples_after) = self._crop_low_res
            shape = tf.shape(low_resolution)
            low_resolution = low_resolution[
                :, chirps_before : shape[1] - chirps_after, samples_before : shape[2] - samples_after
            ]
        # remove the bias of each low-resolution chirp (its mean over its own samples), as a radar with the smaller
        # bandwidth would; the DatasetCreator does this for the stored factor, a crop to a higher factor needs it again
        low_resolution = low_resolution - tf.reduce_mean(low_resolution, axis=2, keepdims=True)

        high_resolution = tf.io.parse_tensor(feature_dict["high_resolution"], tf.float32)
        high_resolution = tf.reshape(high_resolution, feature_dict["high_resolution_shape"])

        return low_resolution, high_resolution, {"index": index, "location": feature_dict["location"]}

    def _range_doppler_maps(self, ds_type, num_total, max_examples, zero_paddings, caching):
        """
        Dataset of the (unbatched) complex range-Doppler maps of one TFRecord file.

        Args:
            ds_type: 'train', 'val' or 'test'
            num_total: number of examples in the TFRecord file
            max_examples: None or maximum number of examples. A subset that is evenly spread
                over the file is used.
        """

        dataset = tf.data.TFRecordDataset(os.path.join(self.tfrecord_folder, ds_type + ".tfrecord")).enumerate()
        if max_examples is not None and max_examples < num_total:
            dataset = dataset.shard(num_shards=num_total // max_examples, index=0).take(max_examples)
        dataset = dataset.map(self._parse_example, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.map(
            lambda low_res, high_res, info: (
                rD_processing(low_res, zero_paddings=zero_paddings),
                rD_processing(high_res),
                info,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        # Remove training examples that have bins with magnitude 0, because they distort the loss when a
        # logarithm is used.
        if ds_type == "train":
            dataset = dataset.filter(
                lambda low_res, high_res, info: tf.reduce_all(low_res != 0.0) and tf.reduce_all(high_res != 0.0)
            )

        if caching:
            dataset = dataset.cache()

        return dataset

    @gin.configurable
    def load_datasets(
        self,
        batch_sizes,
        zero_padding,
        num_input_frames=None,
        sampling_rate=None,
        caching=True,
        shuffle_seed=42,
        max_examples=None,
        num_train_eval_examples=512,
    ):
        """
        Load the datasets.

        Args:
            batch_sizes: dict with the batch sizes for 'train', 'val' and 'test'
            zero_padding: whether to zero-pad the low-resolution signal to the high-resolution size before the FFTs
            num_input_frames: number of low-resolution frames at the input of the model. The most recent
                frames of the stored ones are used. None: all stored frames.
            sampling_rate: super-resolution factor in range and Doppler, i.e. a low-resolution frame has
                1 / sampling_rate of the samples and chirps of a high-resolution frame. None: the factor
                of the TFRecord files. A multiple of that factor is obtained by keeping only the center
                samples and chirps of the stored low-resolution frames.
            caching: whether to cache the range-Doppler maps in memory
            shuffle_seed: seed for shuffling the training set
            max_examples: None or dict with the maximum number of examples for 'train', 'val' and 'test'
                (for quick tests). Subsets that are evenly spread over the TFRecord files are used.
            num_train_eval_examples: size of the fixed subset of the training set ('train_eval') on which the
                loss is evaluated after each epoch in the same way as on the validation set

        Returns:
            datasets: dict with the datasets
                'train':      shuffled, the last incomplete batch is dropped
                'train_eval': fixed subset of the training set, not shuffled
                'val', 'test': all examples in the order of the TFRecord files
            data_transformer: DataTransformer configured for these datasets
            dataset_info: metadata of the TFRecord files (adapted to sampling_rate and num_input_frames) plus
                'paddings_low_res' (the zero-padding of rD_processing, None without zero-padding) and
                'num_examples', a dict with the number of examples of 'val' and 'test'
        """

        with open(os.path.join(self.tfrecord_folder, "metadata.json"), mode="r", encoding="utf-8") as file:
            meta_data_ds = json.load(file)

        stored_rate = meta_data_ds["factor_downsampling"]
        if sampling_rate is not None and sampling_rate != stored_rate:
            if sampling_rate % stored_rate != 0:
                raise ValueError(
                    f"sampling_rate = {sampling_rate} is not possible, it must be a multiple of the factor "
                    f"{stored_rate} of the TFRecord files!"
                )
            crop = []
            for key_discarded, key_total in [("discarded_chirps", "num_chirps"), ("discarded_samples", "num_samples")]:
                discarded = meta_data_ds[key_discarded]
                if discarded[0] != discarded[1]:
                    raise ValueError("A higher sampling_rate needs TFRecord files with the center samples and chirps!")
                num_cut = meta_data_ds[key_total] - sum(discarded) - meta_data_ds[key_total] // sampling_rate
                crop.append((num_cut // 2, num_cut - num_cut // 2))
                meta_data_ds[key_discarded] = [discarded[0] + crop[-1][0], discarded[1] + crop[-1][1]]
            self._crop_low_res = tuple(crop)
            meta_data_ds["factor_downsampling"] = sampling_rate

        if zero_padding:
            paddings = {"samples": meta_data_ds["discarded_samples"], "chirps": meta_data_ds["discarded_chirps"]}
        else:
            paddings = None
        meta_data_ds["paddings_low_res"] = paddings

        if num_input_frames is not None:
            if not 1 <= num_input_frames <= meta_data_ds["num_frames"]:
                raise ValueError(
                    f"num_input_frames = {num_input_frames} is not possible, the TFRecord files contain "
                    f"{meta_data_ds['num_frames']} frames per example!"
                )
            self._num_input_frames = num_input_frames
            meta_data_ds["num_frames"] = num_input_frames

        max_examples = max_examples or {}
        num_total = {ds_type: meta_data_ds[f"num_{ds_type}_examples"] for ds_type in ["train", "val", "test"]}
        num_examples = {
            ds_type: min(num_total[ds_type], max_examples.get(ds_type) or num_total[ds_type])
            for ds_type in ["train", "val", "test"]
        }

        logger.info("------------------------Loading and preparing the datasets------------------------")
        maps = {
            ds_type: self._range_doppler_maps(ds_type, num_total[ds_type], max_examples.get(ds_type), paddings, caching)
            for ds_type in ["train", "val", "test"]
        }
        # subset of the training set that is evenly spread over the training examples (and therefore
        # over the recording locations), taken from the cached maps of the training set
        num_train_eval = min(num_train_eval_examples, num_examples["train"])
        maps["train_eval"] = (
            maps["train"].shard(num_shards=num_examples["train"] // num_train_eval, index=0).take(num_train_eval)
        )

        datasets = {
            "train": maps["train"]
            .shuffle(num_examples["train"], seed=shuffle_seed)
            .batch(batch_sizes["train"], drop_remainder=True)
            .prefetch(tf.data.AUTOTUNE),
            "train_eval": maps["train_eval"].batch(batch_sizes["val"]).prefetch(tf.data.AUTOTUNE),
            "val": maps["val"].batch(batch_sizes["val"]).prefetch(tf.data.AUTOTUNE),
            "test": maps["test"].batch(batch_sizes["test"]).prefetch(tf.data.AUTOTUNE),
        }

        data_transformer = DataTransformer(meta_data_ds=meta_data_ds)
        logger.info(f"Shapes of the examples: {data_transformer.get_data_shapes()}")
        logger.info(f"Number of examples: {num_examples} (before training examples with zero-valued bins are removed)")

        dataset_info = dict(meta_data_ds)
        dataset_info["num_examples"] = {"val": num_examples["val"], "test": num_examples["test"]}

        return datasets, data_transformer, dataset_info
