import json
import logging
import os
from pathlib import Path

import gin
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)


@gin.configurable
class DatasetCreator:
    """
    Creates the TFRecord files (train/val/test) from the recorded radar frames.

    Expected structure of the raw dataset:
        base_dir/<location>/<recording>.npy
    Each .npy file holds one recording as float array of shape (frames, chirps, samples),
    i.e. the real-valued baseband signal with fast time as last axis.

    One example consists of
        low_resolution:  (num_frames, chirps / sampling_rate, samples / sampling_rate)
                         `num_frames` consecutive frames, truncated to the center chirps and samples and then
                         pre-processed (mean of each chirp over the kept samples), as by a radar with the
                         lower bandwidth and the shorter frame, which does not know the other samples
        high_resolution: (1, chirps, samples), the last of these frames at full resolution, pre-processed
        location:        index of the recording location

    Both are stored in time domain. The range-Doppler processing happens in the DatasetLoader.
    The split into training, validation and test set is done by location.
    """

    def __init__(
        self,
        base_dir,
        tfrecord_folder,
        train_types,
        val_types,
        test_types,
        num_frames,
        shift_window,
        sampling_rate,
        indoor_locations=(),
    ):
        """
        Args:
            base_dir: directory of the raw dataset.
            tfrecord_folder: output directory, must not exist yet.
            train_types, val_types, test_types: lists of location names (subdirectories of base_dir).
            num_frames: number of consecutive frames per example.
            shift_window: step (in frames) between the first frames of consecutive examples.
                With shift_window = num_frames the examples do not overlap.
            sampling_rate: factor by which the number of samples and chirps is reduced.
            indoor_locations: names of the locations that are indoor environments, all others are outdoor.
                Only stored in the metadata, for evaluations per environment.
        """

        all_types = train_types + val_types + test_types
        if len(all_types) != len(set(all_types)):
            raise ValueError("The locations for training, validation and testing must be disjoint!")

        self.base_dir = base_dir
        self.tfrecord_folder = tfrecord_folder
        self.types = {"train": train_types, "val": val_types, "test": test_types}
        self.num_frames = num_frames
        self.shift_window = shift_window
        self.sampling_rate = sampling_rate
        self.locations = all_types
        self.indoor_locations = list(indoor_locations)
        self.num_chirps = None  # set by the first recording

    def _kept_slice(self, num_total):
        """Returns the slice of the kept center samples and the number of discarded samples [before, after]."""
        num_keep = num_total // self.sampling_rate
        num_discard = num_total - num_keep
        start = num_discard // 2
        return slice(start, start + num_keep), [start, num_discard - start]

    def _initialize_sizes(self, frame):
        self.num_chirps, self.num_samples = frame.shape
        self.slice_chirps_low_res, self.discarded_chirps = self._kept_slice(self.num_chirps)
        self.slice_samples_low_res, self.discarded_samples = self._kept_slice(self.num_samples)

    @staticmethod
    def _preprocess(frame):
        """Removes the bias of each chirp of a frame (chirps, samples)."""
        frame = frame - np.average(frame, 1)[:, None]
        return frame.astype(np.float32, copy=False)

    def _downsample(self, frame):
        if frame.shape != (self.num_chirps, self.num_samples):
            raise ValueError(f"Radar frame has incompatible shape {frame.shape}!")
        return frame[self.slice_chirps_low_res, self.slice_samples_low_res]

    def _examples(self, location):
        """Generator over the (low_resolution, high_resolution) examples of one location."""
        recordings = sorted((Path(self.base_dir) / location).glob("*.npy"))
        if not recordings:
            raise FileNotFoundError(f"No recordings (*.npy) found for location '{location}' in {self.base_dir}")

        for npy_file in recordings:
            frames = np.load(npy_file)
            if self.num_chirps is None:
                self._initialize_sizes(frames[0])

            for idx_start in range(0, len(frames) - self.num_frames + 1, self.shift_window):
                window = frames[idx_start : idx_start + self.num_frames]
                # truncate first, then pre-process: the bias of the low-resolution chirps is their mean over
                # the kept samples, not over all samples of the high-resolution chirp
                low_resolution = np.stack([self._preprocess(self._downsample(frame)) for frame in window])
                # only the last frame is used as ground truth
                high_resolution = self._preprocess(window[-1])[np.newaxis, ...]
                yield low_resolution, high_resolution

    @staticmethod
    def _serialize(low_resolution, high_resolution, idx_location):
        def bytes_feature(array):
            return tf.train.Feature(bytes_list=tf.train.BytesList(value=[tf.io.serialize_tensor(array).numpy()]))

        def int64_feature(values):
            return tf.train.Feature(int64_list=tf.train.Int64List(value=values))

        feature = {
            "low_resolution": bytes_feature(low_resolution),
            "low_resolution_shape": int64_feature(low_resolution.shape),
            "high_resolution": bytes_feature(high_resolution),
            "high_resolution_shape": int64_feature(high_resolution.shape),
            "location": int64_feature([idx_location]),  # index into "locations" of metadata.json
        }
        return tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString()

    def creating_action(self):
        """Write train.tfrecord, val.tfrecord, test.tfrecord and metadata.json to the TFRecord folder."""

        os.makedirs(self.tfrecord_folder, exist_ok=False)
        logger.info("------------------------Starting to create TFRecord files------------------------")

        num_examples = {}
        for ds_type, locations in self.types.items():
            num_examples[ds_type] = 0
            with tf.io.TFRecordWriter(os.path.join(self.tfrecord_folder, f"{ds_type}.tfrecord")) as writer:
                for location in locations:
                    idx_location = self.locations.index(location)
                    num_examples_location = 0
                    for low_resolution, high_resolution in self._examples(location):
                        writer.write(self._serialize(low_resolution, high_resolution, idx_location))
                        num_examples_location += 1
                    logger.info(f"{ds_type}: {num_examples_location} examples from location '{location}'")
                    num_examples[ds_type] += num_examples_location
            logger.info(f"The TFRecord file of the {ds_type} dataset contains {num_examples[ds_type]} examples.")

        metadata = {
            "base_dir_data": self.base_dir,
            "train": self.types["train"],
            "val": self.types["val"],
            "test": self.types["test"],
            "locations": self.locations,
            "environments": ["indoor" if loc in self.indoor_locations else "outdoor" for loc in self.locations],
            "num_samples": self.num_samples,
            "num_chirps": self.num_chirps,
            "factor_downsampling": self.sampling_rate,
            "discarded_samples": self.discarded_samples,
            "discarded_chirps": self.discarded_chirps,
            "num_frames": self.num_frames,
            "stride_frames": self.shift_window,
            "num_train_examples": num_examples["train"],
            "num_val_examples": num_examples["val"],
            "num_test_examples": num_examples["test"],
        }
        with open(os.path.join(self.tfrecord_folder, "metadata.json"), mode="w", encoding="utf-8") as write_file:
            json.dump(metadata, write_file, indent=4)

        logger.info("------------------------Finished creating TFRecord files------------------------")
