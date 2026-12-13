"""
Prepare the dataset for publication.

    python scripts/make_dataset_videos.py [--locations NAME ...] [--workers N] [--no_videos]

Copy README.md and example.py from dataset_release/ to the dataset directory set in configs/paths.gin.
Unless --no_videos is set, use FFmpeg to create one video per location (all locations by default).

Each video shows every high-resolution range-Doppler map in chronological order at the radar's
frame rate, with no gaps between recordings. All videos use the same color scale.
The script overwrites existing videos at <dataset_dir>/<location>/metadata/<location>.mp4.
"""

import argparse
import glob
import os
import re
import shutil
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "dataset_release"))

import example
from utils import project

FRAME_RATE = 10  # frames per second of the radar
VMIN_DB, VMAX_DB = -50.0, 45.0  # color scale of all videos


def recording_time(path):
    """Recording time from the file name <location>_<year>_<month>_<day>_<hour>_<minute>_<second>.npy."""
    match = re.search(r"_(\d{4})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})\.npy$", path)
    if match is None:
        return ""
    year, month, day, hour, minute, second = (int(value) for value in match.groups())
    return f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}"


def make_video(args):
    dataset_dir, location = args
    recordings = sorted(glob.glob(os.path.join(dataset_dir, location, "*.npy")))
    if not recordings:
        return location, 0

    fig, ax = plt.subplots(figsize=(4.8, 6.0), dpi=100)
    num_range_bins, num_doppler_bins = example.NUM_SAMPLES // 2, example.NUM_CHIRPS
    image = ax.imshow(
        np.zeros((num_range_bins, num_doppler_bins)),
        vmin=VMIN_DB,
        vmax=VMAX_DB,
        aspect="auto",
        interpolation="none",
        origin="lower",
        extent=example.axes_extent(num_range_bins, num_doppler_bins),
    )
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Range (m)")
    fig.colorbar(image, ax=ax, label="Power (dB)")
    title = ax.set_title("location\nrecording", fontsize=10)  # placeholder with two lines for the layout
    fig.tight_layout()

    out_dir = os.path.join(dataset_dir, location, "metadata")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{location}.mp4")
    path_tmp = os.path.join(out_dir, f".{location}_tmp.mp4")

    writer = FFMpegWriter(fps=FRAME_RATE, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "28"])
    num_frames = 0
    with writer.saving(fig, path_tmp, dpi=100):
        for i, recording in enumerate(recordings):
            frames = np.load(recording)
            time = recording_time(recording)
            for j, frame in enumerate(frames):
                rd_map = example.range_doppler_map(example.remove_bias(frame))
                image.set_data(example.power_db(rd_map))
                title.set_text(f"{location}\nrecording {i + 1}/{len(recordings)} ({time}), frame {j + 1}/{len(frames)}")
                writer.grab_frame()
                num_frames += 1
    plt.close(fig)
    os.replace(path_tmp, path)
    return location, num_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--locations", nargs="+", help="names of the locations (default: all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes")
    parser.add_argument("--no_videos", action="store_true", help="only copy the documentation")
    args = parser.parse_args()

    dataset_dir = os.path.join(REPO_ROOT, project.read_paths()["dataset_dir"])

    for file in ["README.md", "example.py"]:
        shutil.copyfile(os.path.join(REPO_ROOT, "dataset_release", file), os.path.join(dataset_dir, file))
    print(f"Copied README.md and example.py to {dataset_dir}")

    if args.no_videos:
        return
    locations = args.locations or sorted(
        d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))
    )
    with Pool(args.workers) as pool:
        for location, num_frames in pool.imap_unordered(make_video, [(dataset_dir, loc) for loc in locations]):
            print(f"{location}: {num_frames} frames", flush=True)


if __name__ == "__main__":
    main()
