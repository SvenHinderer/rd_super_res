"""
Compare range-Doppler maps from saved runs on one recording or a folder of recordings.

    python scripts/show_recording.py PATH --run_name RUN [RUN ...] [--frame -1] [--out DIR]
                                     [--dummy] [--epochs N] [--no_show]

    python scripts/show_recording.py my_recordings/test123.npy --run_name zpfft_g2_s1 unet_s1 r0_s1
    python scripts/show_recording.py my_recordings/ --run_name r0_s1 --no_show

To call the function from Python, start in the repository root.

    from scripts.show_recording import show_recording

    results = show_recording(["zpfft_g2_s1", "unet_s1", "r0_s1"], "my_recordings/test123.npy")

Each .npy file holds real baseband samples with shape (frames, 64, 512). See dataset_release/README.md.
The selected frame defaults to the last frame. Multi-frame models also use the preceding frames.
Each run uses its saved settings, evaluation pre-processing and checkpoint. The script needs
configs/paths.gin and metadata.json from the TFRecord directory. It reads no TFRecord files.

For each recording, the script prints RMSE, NMSE and LSD per run and saves a PDF in recordings/
or --out. Each figure compares the zero-padded input, model outputs and high-resolution reference.
Use --no_show to save the figures without opening them.
"""

import argparse
import glob
import logging
import math
import os
import sys

# Keras 2 instead of Keras 3; must be set before TensorFlow is imported
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import gin
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO_ROOT, os.path.join(REPO_ROOT, "scripts")]

from evaluation.evaluation import EvalLoop, restore_model_weights
from evaluation.visualization import get_extent, resolution_calculation
from losses import LossWrapper
from main import configure_gpus, parse_configuration, resolve_binds
from models.models import choose_model
from utils import project
from utils.datasets_creator import DatasetCreator
from utils.datasets_loader import DatasetLoader
from utils.range_doppler import first_evaluated_row, rD_processing

# color scale, grayed-out ranges and fonts of the figures of the paper. make_figures selects the Matplotlib
# backend without windows when it is imported, so the backend is restored.
_backend = matplotlib.get_backend()
from make_figures import DEFAULT_FONT_SIZE, db_color_range, excluded_ranges, to_db

matplotlib.use(_backend)
plt.rcParams.update({"font.size": DEFAULT_FONT_SIZE, "axes.titlesize": DEFAULT_FONT_SIZE})

METRICS = {"rmse_lin": "RMSE", "nmse_db": "NMSE (dB)", "lsd": "LSD"}  # key in losses.py -> title of the column
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "recordings")


def load_recordings(path):
    """Dict name -> frames (frames, chirps, samples) of a recording (.npy) or of all recordings of a folder."""
    files = sorted(glob.glob(os.path.join(path, "*.npy"))) if os.path.isdir(path) else [path]
    if not files:
        raise FileNotFoundError(f"No recordings (*.npy) found in {path}")
    return {os.path.splitext(os.path.basename(file))[0]: np.load(file) for file in files}


def input_frames(frames, frame, num_frames, shape, name, run_name):
    """The `num_frames` frames of a recording that end with the frame `frame`, the input frames of a run."""
    if frames.ndim != 3 or frames.shape[1:] != shape:
        raise ValueError(
            f"{name}: '{run_name}' needs a recording of the shape (frames, chirps, samples) = "
            f"(frames, {shape[0]}, {shape[1]}), but its shape is {frames.shape}."
        )
    stop = frame + 1 if frame >= 0 else len(frames) + frame + 1
    if not 1 <= stop <= len(frames):
        raise ValueError(f"{name}: there is no frame {frame}, the recording has {len(frames)} frames.")
    if stop < num_frames:
        raise ValueError(
            f"{name}: '{run_name}' needs {num_frames} input frames, but the recording has only {stop} up to "
            f"frame {frame}."
        )
    return frames[stop - num_frames : stop]


def super_resolve(run_name, recordings, frame=-1, dummy=False, epochs=None):
    """
    Applies a run to the frame `frame` of each recording, with the saved settings and the evaluated checkpoint
    of the run as `python main.py --run_name <run> --eval_only`.

    Returns a dict with 'factor' (super-resolution factor of the run), the linear-scale magnitudes 'low_res'
    (zero-padded map of the most recent input frame), 'super_res' and 'high_res', each of shape (recordings,
    range bins, Doppler bins), and 'metrics', a dict key -> values (recordings,).
    """
    run_dir = os.path.join(project.output_root(dummy, epochs), run_name)
    args = argparse.Namespace(run_name=run_name, eval_only=True, gin_bind=[], dummy=dummy, epochs=epochs)
    parse_configuration(args, resolve_binds(args, run_dir))
    settings = gin.get_bindings("experiment")  # of main.experiment: model_name, ckpt_type

    # the model as in main.experiment; of the datasets only the metadata is used, no TFRecord file is read
    _, data_transformer, dataset_info = DatasetLoader().load_datasets()
    shapes = data_transformer.get_data_shapes()
    model = choose_model(settings["model_name"], shapes, data_transformer, dataset_info)
    model(tf.zeros((1, *shapes["low_res"])))  # create the weights
    checkpoint = "no weights"
    if model.trainable_variables:
        _, epoch = restore_model_weights(model, os.path.join(run_dir, settings["ckpt_type"]))
        checkpoint = f"{settings['ckpt_type']} of epoch {epoch}"
    factor, num_frames = dataset_info["factor_downsampling"], dataset_info["num_frames"]
    print(f"{run_name}: {model.name}, {checkpoint}, factor {factor}, {num_frames} input frame(s)")

    # complex maps as in the data pipeline: low-res. frames and bias removal of the DatasetCreator, FFTs of the
    # DatasetLoader (zero-padded or not, as the run needs them)
    shape = (dataset_info["num_chirps"], dataset_info["num_samples"])
    creator = DatasetCreator(sampling_rate=factor)
    creator._initialize_sizes(np.empty(shape))
    zero_paddings = {"samples": dataset_info["discarded_samples"], "chirps": dataset_info["discarded_chirps"]}
    batches, low_res_maps = [], []
    for i, (name, frames) in enumerate(recordings.items()):
        window = input_frames(frames, frame, num_frames, shape, name, run_name)
        low_res = np.stack([creator._preprocess(creator._downsample(f)) for f in window])
        high_res = creator._preprocess(window[-1])[np.newaxis]
        low_res_cplx = rD_processing(low_res, zero_paddings=dataset_info["paddings_low_res"])
        high_res_cplx = rD_processing(high_res)
        info = {"index": tf.constant([i]), "location": tf.constant([-1])}
        batches.append((low_res_cplx[tf.newaxis], high_res_cplx[tf.newaxis], info))
        # the zero-padded map of the most recent frame for the figure, also for runs without zero-padding
        low_res_maps.append(np.abs(rD_processing(low_res[-1:], zero_paddings=zero_paddings))[..., 0])

    # model output and metrics as in the evaluation (EvalLoop, metrics from the minimum range on)
    metrics = LossWrapper(list(METRICS), [0.0] * len(METRICS), [True] * len(METRICS), data_transformer)
    result = EvalLoop(model, data_transformer, metrics).run(batches, example_positions=range(len(batches)))
    return {
        "factor": factor,
        "low_res": np.stack(low_res_maps),
        "super_res": result.examples["super_res"],
        "high_res": result.examples["high_res"],
        "metrics": result.losses,
    }


def plot_maps(maps, notes, title, range_res, velocity_res, min_range_m):
    """
    Figure with the maps (dict title -> linear-scale magnitudes; the last one is the high-resolution map) in dB
    on the color scale of the high-resolution map. notes: dict title -> second line of the title.
    """
    maps_db = {key: to_db(magnitude) for key, magnitude in maps.items()}
    high_res = list(maps_db.values())[-1]
    # as in make_figures.py: color scale from the minimum range on, the excluded ranges below it are grayed out
    vmin, vmax = db_color_range(high_res[first_evaluated_row(min_range_m, range_res) :])
    grey = excluded_ranges(min_range_m, range_res)
    extent = get_extent(range_res, velocity_res, *high_res.shape)

    columns = min(len(maps), 5)
    rows = math.ceil(len(maps) / columns)
    size = (1.9 * columns + 0.9, 3.4 * rows + 0.3)
    fig, axes = plt.subplots(rows, columns, figsize=size, sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax in axes.flat[len(maps) :]:
        ax.axis("off")
    for ax, (key, map_db) in zip(axes.flat, maps_db.items()):
        image = ax.imshow(
            map_db, vmin=vmin, vmax=vmax, aspect="auto", interpolation="none", origin="lower", extent=extent
        )
        if grey:
            ax.axhspan(extent[2], grey, color="0.6", alpha=0.7, lw=0)
        ax.set_title(f"{key}\n{notes.get(key, '')}")
        ax.set_xlabel("Velocity (m/s)")
        ax.tick_params(labelbottom=True)  # also in the upper rows
    for ax in axes[:, 0]:
        ax.set_ylabel("Range (m)")
    fig.colorbar(image, ax=axes, label="Power (dB)", aspect=30 * rows, pad=0.02)
    fig.suptitle(title)
    return fig


def show_recording(run_names, path, frame=-1, out_dir=None, show=True, dummy=False, epochs=None):
    """
    Figure and metrics of one recording (.npy) or of each recording of a folder, see the top of this file.

    Args:
        run_names: name or list of names of the runs, e.g. ["zpfft_g2_s1", "r0_s1"]
        path: recording (.npy) or folder with recordings
        frame: index of the frame that is super-resolved (the input frames of a run end with it), -1: the last
        out_dir: folder for the figures <recording>.pdf, default: recordings/ in the repository
        show: show the figures in windows
        dummy, epochs: use the runs of `scripts/run.sh --dummy` or `--epochs N`

    Returns:
        dict recording -> {"maps": dict title -> linear-scale magnitudes (range bins, Doppler bins),
        "metrics": dict run -> dict with 'rmse_lin', 'nmse_db' and 'lsd'}
    """
    run_names = [run_names] if isinstance(run_names, str) else list(run_names)
    recordings = load_recordings(path)
    out_dir = os.path.abspath(out_dir or DEFAULT_OUT_DIR)
    working_dir = os.getcwd()
    os.chdir(REPO_ROOT)  # the paths of the configuration are relative to the repository root
    try:
        outputs = {run: super_resolve(run, recordings, frame, dummy, epochs) for run in run_names}
    finally:
        os.chdir(working_dir)
    # radar parameters for the axes and minimum range of the metrics, from the configuration of the last run
    range_res, velocity_res = resolution_calculation()
    min_range_m = gin.query_parameter("%min_range_m")

    os.makedirs(out_dir, exist_ok=True)
    width = max(len(run) for run in outputs)
    results = {}
    for i, (name, frames) in enumerate(recordings.items()):
        low_res = {f"Low-res., factor {out['factor']}": out["low_res"][i] for out in outputs.values()}
        super_res = {run: out["super_res"][i] for run, out in outputs.items()}
        maps = {**low_res, **super_res, "High-res.": outputs[run_names[0]]["high_res"][i]}
        metrics = {run: {key: float(out["metrics"][key][i]) for key in METRICS} for run, out in outputs.items()}
        results[name] = {"maps": maps, "metrics": metrics}

        title = f"{name}, frame {frame % len(frames)}"
        print(f"\n{title}\n{'run':<{width}}" + "".join(f"{column:>12}" for column in METRICS.values()))
        notes = dict.fromkeys(low_res, "zero-padded FFT")  # second line of the titles of the maps
        for run, values in metrics.items():
            print(f"{run:<{width}}" + "".join(f"{values[key]:12.4f}" for key in METRICS))
            notes[run] = f"NMSE {values['nmse_db']:.1f} dB, LSD {values['lsd']:.3f}"
        fig = plot_maps(maps, notes, title, range_res, velocity_res, min_range_m)
        fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
        if not show:
            plt.close(fig)
    print(f"\nFigures written to {out_dir}")
    if show:
        plt.show()
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_name", nargs="+", required=True, help="one or more runs, e.g. zpfft_g2_s1 r0_s1")
    parser.add_argument("path", nargs="?", help="recording (.npy) or folder with recordings")
    parser.add_argument("--frame", type=int, default=-1, help="index of the super-resolved frame (default: the last)")
    parser.add_argument("--out", help=f"folder for the figures (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--dummy", action="store_true", help="use the dummy runs")
    parser.add_argument("--epochs", type=int, help="use the runs of scripts/run.sh --epochs N")
    parser.add_argument("--no_show", action="store_true", help="only save the figures")
    args = parser.parse_args()
    if args.path is None:  # "--run_name a b path": argparse takes the path as the last run name
        *args.run_name, args.path = args.run_name
    if not args.run_name:
        parser.error("--run_name and the path of a recording are required.")
    return args


if __name__ == "__main__":
    if len(sys.argv) > 1:
        args = parse_args()
        logging.getLogger("tensorflow").setLevel(logging.ERROR)  # no warnings about the tracing of functions
        configure_gpus()
        show_recording(args.run_name, args.path, args.frame, args.out, not args.no_show, args.dummy, args.epochs)
    else:  # without arguments, e.g. run in Spyder: only the functions are defined, call show_recording(...)
        print(__doc__)
