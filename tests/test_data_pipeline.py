"""
End-to-end test of the data pipeline with synthetic recordings: raw frames -> TFRecord files (DatasetCreator) ->
complex range-Doppler maps and network input (DatasetLoader, DataTransformer), against the NumPy reference that
is published with the dataset (dataset_release/example.py).
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest

# repository root on the path, so that this file can also be run directly (e.g. in Spyder)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# imported first: it sets the environment (TensorFlow on the CPU, Keras 2) before TensorFlow is imported
from tests.helpers import REPO_ROOT, setup

import numpy as np

from utils.datasets_creator import DatasetCreator
from utils.datasets_loader import DatasetLoader

_spec = importlib.util.spec_from_file_location("example", os.path.join(REPO_ROOT, "dataset_release", "example.py"))
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)

LOCATIONS = {"train": ["train_a", "train_b"], "val": ["val_a"], "test": ["test_a"]}
NUM_RECORDINGS = 2  # per location, one example of 8 frames each
SHAPE = (8, 64, 512)  # frames, chirps, samples


def relative_error(estimate, reference):
    return float(np.linalg.norm(estimate - reference) / np.linalg.norm(reference))


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        raw_dir = os.path.join(cls.tmp.name, "raw")
        cls.tfrecord_dir = os.path.join(cls.tmp.name, "tfrecords")
        rng = np.random.default_rng(0)
        m, n = np.arange(SHAPE[1])[:, None], np.arange(SHAPE[2])[None]
        cls.recordings = {split: [] for split in LOCATIONS}
        for split, locations in LOCATIONS.items():
            for location in locations:
                os.makedirs(os.path.join(raw_dir, location))
                for k in range(NUM_RECORDINGS):
                    # noise, a bias that differs from chirp to chirp and a moving target whose phase changes from
                    # frame to frame (the frames are distinguishable), like an ADC signal
                    frames = rng.standard_normal(SHAPE) + 3.0 + 0.5 * rng.standard_normal((SHAPE[0], SHAPE[1], 1))
                    for f in range(SHAPE[0]):
                        frames[f] += 5.0 * np.cos(2 * np.pi * (7.3 * m / SHAPE[1] + 40.6 * n / SHAPE[2]) + 0.9 * f)
                    np.save(os.path.join(raw_dir, location, f"recording_{k}.npy"), frames.astype(np.float32))
                    cls.recordings[split].append(frames.astype(np.float32).astype(np.float64))
        setup(2)
        DatasetCreator(
            base_dir=raw_dir,
            tfrecord_folder=cls.tfrecord_dir,
            train_types=LOCATIONS["train"],
            val_types=LOCATIONS["val"],
            test_types=LOCATIONS["test"],
            num_frames=8,
            shift_window=8,
            sampling_rate=2,
        ).creating_action()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, factor, frames, zero_padding=True):
        setup(2)
        loader = DatasetLoader(self.tfrecord_dir)
        return loader.load_datasets(
            batch_sizes={"train": 2, "val": 2, "test": 2},
            zero_padding=zero_padding,
            num_input_frames=frames,
            sampling_rate=factor,
            caching=False,
            num_train_eval_examples=2,
        )

    def test_metadata(self):
        with open(os.path.join(self.tfrecord_dir, "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        for split, locations in LOCATIONS.items():
            self.assertEqual(meta[f"num_{split}_examples"], NUM_RECORDINGS * len(locations))
        self.assertEqual((meta["discarded_samples"], meta["discarded_chirps"]), ([128, 128], [16, 16]))

    def test_maps_and_network_input(self):
        """
        high-res. map: last frame, mean of each chirp removed; low-res. maps: the most recent frames in time order,
        truncated to the center samples and chirps, mean of each chirp over the kept samples removed, zero-padded
        or not (the bins of the low-res. frame); the DC range bin dropped. Factor 4 from the TFRecord files of
        factor 2. The network input and target are the transformed maps, channel by channel.
        """
        cases = [(2, 8, True), (2, 1, True), (4, 8, True), (4, 1, True), (2, 1, False), (2, 4, False), (4, 8, False)]
        for factor, frames, zero_padding in cases:
            datasets, transformer, info = self.load(factor, frames, zero_padding)
            low_res_shape = (256, 64) if zero_padding else (256 // factor, 64 // factor)
            self.assertEqual(info["factor_downsampling"], factor)
            for split in ("val", "test"):
                count = 0
                for low, high, batch_info in datasets[split]:
                    for b in range(low.shape[0]):
                        recording = self.recordings[split][int(batch_info["index"][b])]
                        expected_high = example.range_doppler_map(example.remove_bias(recording[-1]))
                        expected_low = np.stack(
                            [
                                example.range_doppler_map(
                                    example.remove_bias(example.low_resolution(frame, factor)),
                                    zero_pad_to=SHAPE[1:] if zero_padding else None,
                                )
                                for frame in recording[-frames:]
                            ],
                            axis=-1,
                        )
                        message = f"{split}, factor {factor}, {frames} frame(s), zero-padding {zero_padding}"
                        self.assertEqual(low.shape[1:], (*low_res_shape, frames), message)
                        self.assertLess(relative_error(high[b, ..., 0].numpy(), expected_high), 1e-5, message)
                        self.assertLess(relative_error(low[b].numpy(), expected_low), 1e-5, message)
                        # network input: the transformed map of each frame, in the same order (the log10 of weak
                        # bins differs by up to 2e-4 between the float32 FFTs and the NumPy reference)
                        np.testing.assert_allclose(
                            transformer.forward(low[b : b + 1]).numpy()[0],
                            transformer.forward(expected_low[None].astype(np.complex64)).numpy()[0],
                            atol=4e-4,
                        )
                        count += 1
                self.assertEqual(count, NUM_RECORDINGS * len(LOCATIONS[split]))


if __name__ == "__main__":
    unittest.main()
