"""
Generate figures from saved runs and write them to paper/figures/ (paper_dummy/figures/ with --dummy).

    python scripts/make_figures.py [--dummy] [--epochs N] [--only GROUP ...]
                                  [--map_size 2.3 2.3] [--curve_size 1.9 1.75]
                                  [--font_size 9] [--pfa 1e-4] [--map_snr 20]

Each map or curve is saved as a separate PDF with a colorbar or legend. Titles for subcaptions are stored
in the info.json of the map folders. See "Outputs" in README.md for the folder structure.

This example generates 2.0 by 1.7 inch maps with an 8-point font for three figure groups.

    python scripts/make_figures.py --only examples representations cfar --map_size 2.0 1.7 --font_size 8
"""

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import gin
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments
from evaluation.visualization import get_extent, resolution_calculation
from utils import project
from utils.history import History
from utils.range_doppler import FIRST_RANGE_BIN, first_evaluated_row

# width of a column and of the full page of the IEEE journal template in inches
COLUMN_WIDTH = 3.5
PAGE_WIDTH = 7.16

# Times as in the IEEE template, else STIXGeneral (Times-like, shipped with Matplotlib); the math (e.g. |X| in the
# colorbars) in the STIX fonts as well
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)

# Maps and curves are individual figures of a fixed size with the axes at a fixed position (not cropped to the
# tight bounding box), so that they align in LaTeX without differences in scale. See set_layout.
DEFAULT_MAP_SIZE = (2.3, 2.3)  # inches (width, height), with colorbar and labels
DEFAULT_CURVE_SIZE = (1.9, 1.75)  # inches (width, height) without the legend, which is added on the right
DEFAULT_FONT_SIZE = 9.0  # pt, axis and colorbar labels; the tick labels and legends are 1 pt smaller


def _label_margins(draw, size=(4.0, 4.0), box=(1.0, 1.0, 2.0, 2.0)):
    """
    Margins (left, bottom, right, top; inches) that the labels need around the axes (with colorbar) that
    draw(fig, box) draws in box = (left, bottom, width, height; inches): the tight bounding box plus a small pad.
    """
    fig = plt.figure(figsize=size)
    draw(fig, box)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())  # inches
    plt.close(fig)
    left, bottom, width, height = box
    pad = 0.03
    return (left - bb.x0 + pad, bottom - bb.y0 + pad, bb.x1 - left - width + pad, bb.y1 - bottom - height + pad)


def _fit_margins(draws, size, min_extent, error):
    """
    Margins (left, bottom, right, top; inches) that all figures draws[k](fig, box) need in a figure of `size`:
    measured on a large probe, then twice on the actual size, because the tick labels depend on the size of the
    axes. Raises ValueError(error) if the width or height of the box is below min_extent (inches).
    """

    def box(margins):
        left, bottom, right, top = margins
        width, height = size[0] - left - right, size[1] - bottom - top
        if min(width, height) < min_extent:
            raise ValueError(error)
        return left, bottom, width, height

    def measure(**kwargs):
        return tuple(map(max, zip(*[_label_margins(draw, **kwargs) for draw in draws])))

    margins = measure()
    for _ in range(2):
        margins = measure(size=size, box=box(margins))
    box(margins)  # raises if the final margins leave too little room
    return margins


def set_layout(map_size, curve_size, font_size):
    """
    Sets the font size (pt) and the size of the map and curve figures (inches). The room for the labels and the
    colorbar is measured with the widest labels at this font size; the map and the axes of the curves take the
    rest. Sets MAP_SIZE, CURVE_SIZE and the positions (left, bottom, width, height as fractions of the figure)
    MAP_AXES, MAP_COLORBAR_AXES, CURVE_AXES_PLAIN and CURVE_AXES (with room for a second x-axis on top).
    """
    global MAP_SIZE, MAP_AXES, MAP_COLORBAR_AXES, CURVE_SIZE, CURVE_AXES, CURVE_AXES_PLAIN
    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.titlesize": font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.fontsize": font_size - 1,
        }
    )
    gap = bar = 0.09 * font_size / 9.0  # inches between map and colorbar, colorbar width

    def draw_map(vmin, vmax, label, extent=(-5.6, 5.5, 0.0, 9.6)):
        def draw(fig, box):
            left, bottom, width, height = box
            w, h = fig.get_size_inches()
            ax = fig.add_axes((left / w, bottom / h, (width - gap - bar) / w, height / h))
            image = ax.imshow(np.zeros((2, 2)), vmin=vmin, vmax=vmax, aspect="auto", extent=list(extent))
            cax = fig.add_axes(((left + width - bar) / w, bottom / h, bar / w, height / h))
            fig.colorbar(image, cax=cax, label=label)
            ax.set_xlabel("Velocity (m/s)")
            ax.set_ylabel("Range (m)")

        return draw

    # the widest tick and colorbar labels of the maps: whole maps, crops of the resolution maps (range ticks with
    # a decimal, e.g. 3.2), |X|^2 up to five digits
    draws = [
        draw_map(-45.0, 40.0, "Power (dB)"),
        draw_map(-2.5, 1.2, "$\\log_{10} |X|$"),
        draw_map(0.0, 20000.0, "$|X|^{2}$"),
        draw_map(0.0, 1.0, "Target probability"),
        draw_map(-30.0, 0.0, "Rel. power (dB)", (-5.1, -1.5, 2.55, 3.8)),
    ]
    error = f"Map size {map_size} in is too small for the font size {font_size} pt."
    left, bottom, right, top = _fit_margins(draws, map_size, gap + bar + 0.3, error)
    width, height = map_size
    box_width, box_height = width - left - right, height - bottom - top  # map, gap and colorbar
    MAP_SIZE = (width, height)
    MAP_AXES = (left / width, bottom / height, (box_width - gap - bar) / width, box_height / height)
    MAP_COLORBAR_AXES = ((left + box_width - bar) / width, bottom / height, bar / width, box_height / height)

    def draw_curve(second_axis, y_limits, y_label):
        def draw(fig, box):
            left, bottom, width, height = box
            w, h = fig.get_size_inches()
            ax = fig.add_axes((left / w, bottom / h, width / w, height / h))
            ax.set_xlim(0.0, 3.0)
            ax.set_ylim(*y_limits)
            ax.set_xlabel("Separation / $\\Delta_\\mathrm{lr}$")
            ax.set_ylabel(y_label)
            if second_axis:
                top_axis = ax.secondary_xaxis("top", functions=(lambda x: 7.5 * x, lambda x: x / 7.5))
                top_axis.set_xlabel("Range separation (cm)")

        return draw

    error = f"Curve size {curve_size} in is too small for the font size {font_size} pt."
    width, height = curve_size
    CURVE_SIZE = (width, height)
    axes = []
    for second_axis in (False, True):
        # the widest y-tick labels: percentages and the LSD of the size figure (e.g. 0.240)
        draws = [
            draw_curve(second_axis, (-3.0, 103.0), "Detected peaks (%)"),
            draw_curve(second_axis, (0.215, 0.245), "LSD"),
        ]
        left, bottom, right, top = _fit_margins(draws, curve_size, 0.3, error)
        axes.append((left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height))
    # with the second x-axis only the height is smaller, so that the x-axes of both kinds of curves align
    CURVE_AXES_PLAIN = axes[0]
    CURVE_AXES = (*axes[0][:3], axes[1][3])


def save(fig, path, **kwargs):
    """Saves the figure (kwargs: of savefig) and closes it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, **kwargs)
    plt.close(fig)


def colors_of(experiment_lists):
    """
    Color of each list of experiments (a method: one experiment, a family: several): experiments.COLORS of
    its last experiment that has one, else the next unused color of the cycle.
    """
    spare = [f"C{i}" for i in range(10) if f"C{i}" not in experiments.COLORS.values()]
    colors = []
    for names in experiment_lists:
        known = [experiments.COLORS[name] for name in names if name in experiments.COLORS]
        colors.append(known[-1] if known else spare.pop(0) if spare else "k")
    return colors


def save_map(path, rd_map, extent, vmin, vmax, label, cmap="viridis", markers=None, min_range=None, view=None):
    """
    One range-Doppler map as an individual figure with its colorbar (label: label of the colorbar).
    markers: array (num, 2) of (velocity, range). min_range: ranges below it (excluded from all losses and
    metrics) are grayed out. view: shown part (velocity min, max, range min, max), default: the extent.
    """
    fig = plt.figure(figsize=MAP_SIZE)
    ax = fig.add_axes(MAP_AXES)
    image = ax.imshow(
        rd_map, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto", interpolation="none", origin="lower", extent=extent
    )
    fig.colorbar(image, cax=fig.add_axes(MAP_COLORBAR_AXES), label=label)
    if min_range and min_range > extent[2]:
        ax.axhspan(extent[2], min_range, color="0.6", alpha=0.7, lw=0)
    has_markers = markers is not None and len(markers)
    if has_markers:
        ax.plot(markers[:, 0], markers[:, 1], "+", color="r", ms=5, mew=0.8)
    if view is not None or has_markers:  # the markers would extend the axes
        view = extent if view is None else view
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Range (m)")
    save(fig, path)


def curve_figure(axes=None):
    """Figure of the size CURVE_SIZE with axes at `axes` (default: CURVE_AXES_PLAIN)."""
    fig = plt.figure(figsize=CURVE_SIZE)
    return fig, fig.add_axes(CURVE_AXES_PLAIN if axes is None else axes)


def add_legend(fig, ax):
    """
    Legend of the curves right of the axes. The figure is enlarged by the room the legend needs and the axes
    keep their size and position in inches, so that figures with the same legend align.
    """
    legend = ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), borderaxespad=0.0, frameon=False)
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    box = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())  # inches
    pad = 0.04
    new_width = max(width, box.x1 + pad)
    below = max(0.0, pad - box.y0)
    new_height = height + below + max(0.0, box.y1 + pad - height)
    position = ax.get_position()
    fig.set_size_inches(new_width, new_height)
    ax.set_position(
        [
            position.x0 * width / new_width,
            (position.y0 * height + below) / new_height,
            position.width * width / new_width,
            position.height * height / new_height,
        ]
    )


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode="w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(path):
    """Content of a json file, or None if it does not exist."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def first_run(experiment):
    """The run itself if `experiment` is a run id, else the run of the first seed of the experiment."""
    return experiment if experiment in experiments.RUNS else experiments.run_ids_of(experiment)[0]


def results_file(root, experiment, file_name):
    """Path of a file in the results of a run or of the first seed of an experiment."""
    return os.path.join(root, first_run(experiment), project.RESULTS_DIR, file_name)


# ------------------------------------------------------------------------------------------------------
# Training curves
# ------------------------------------------------------------------------------------------------------


def plot_history(ax, history, legend=True):
    """
    Training loss in inference mode after each epoch on the training subset (train), the validation and the
    test set, and the epoch with the lowest validation loss.
    """
    epochs = history.column("epoch")
    ax.plot(epochs, history.column("train_eval_loss"), color="C0", lw=1.0, label="train")
    ax.plot(epochs, history.column("val_loss"), color="C3", lw=1.0, label="validation")
    test = history.column("test_loss")
    if any(math.isfinite(value) for value in test):  # NaN if the training had no test set
        ax.plot(epochs, test, color="C2", lw=1.0, label="test")
    best_epoch, best_loss = history.best()
    if best_epoch is not None:
        ax.axvline(best_epoch, color="C3", lw=0.6, ls=":")
        ax.plot([best_epoch], [best_loss], "o", color="C3", ms=3, label=f"lowest validation loss (epoch {best_epoch})")
    ax.grid(True, lw=0.3)
    if legend:
        ax.legend(frameon=False)


def make_training_figures(root, out_dir):
    """
    training/<run>.pdf: training curves of each trained run, training/overview.pdf: the curves of all runs,
    titled with the run names.
    """
    histories = [(run, History(os.path.join(root, run))) for run in experiments.RUNS]
    histories = [(run, history) for run, history in histories if len(history) > 0]
    if not histories:
        return

    for run, history in histories:
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4))
        plot_history(ax, history)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss")
        save(fig, os.path.join(out_dir, "training", f"{run}.pdf"), bbox_inches="tight", pad_inches=0.02)

    num_columns = 4
    num_rows = math.ceil(len(histories) / num_columns)
    fig, axes = plt.subplots(
        num_rows, num_columns, figsize=(PAGE_WIDTH * 1.5, 1.8 * num_rows), squeeze=False, constrained_layout=True
    )
    for ax in axes.flat[len(histories) :]:
        ax.axis("off")
    for ax, (run, history) in zip(axes.flat, histories):
        plot_history(ax, history, legend=False)
        ax.set_title(run)
    axes.flat[0].legend(frameon=False)
    save(fig, os.path.join(out_dir, "training", "overview.pdf"), bbox_inches="tight", pad_inches=0.02)


# ------------------------------------------------------------------------------------------------------
# Range-Doppler maps of test examples
# ------------------------------------------------------------------------------------------------------


def load_examples(root, experiment):
    """Saved maps of a run, or of the first seed of an experiment, or None."""
    path = results_file(root, experiment, "examples.npz")
    return np.load(path) if os.path.exists(path) else None


def factor_of(experiment):
    """Super-resolution factor of an experiment or run (sampling_rate of its bindings, else 2 as in config.gin)."""
    for bind in experiments.RUNS[first_run(experiment)]:
        key, _, value = bind.partition("=")
        if key.strip() == "sampling_rate":
            return int(value)
    return 2


# runs whose input is the zero-padded low-res. map, for each factor
ZERO_PADDED_INPUT = {2: "zpfft", 4: "zpfft_x4"}


def load_maps(root, experiment):
    """
    Saved maps of a run (load_examples) plus both low-res. inputs: 'low_res_zero_padding' (zero-padded to the
    high-res. grid) and 'low_res_no_zero_padding' (the bins of the low-res. frame), which is every f-th bin of the
    former (see coincident_bins). For a run whose input is not zero-padded, the zero-padded map comes from the
    zero-padded FFT run of its factor (same test examples).
    """
    examples = load_examples(root, experiment)
    if examples is None:
        return None
    maps = dict(examples)
    f = factor_of(experiment)
    zero_padded = None
    if maps["low_res"].shape[1:] == maps["high_res"].shape[1:]:
        zero_padded = maps["low_res"]
    else:
        maps["low_res_no_zero_padding"] = maps["low_res"]
        reference = load_examples(root, ZERO_PADDED_INPUT[f])
        if reference is not None and np.array_equal(reference["index"], maps["index"]):
            zero_padded = reference["low_res"]
    if zero_padded is not None:
        maps["low_res_zero_padding"] = zero_padded
        maps["low_res_no_zero_padding"] = zero_padded[:, f - 1 :: f, ::f]
    return maps


def to_db(magnitude):
    return 20.0 * np.log10(np.maximum(magnitude, 1e-12))


def db_color_range(map_db):
    """Color scale (vmin, vmax) of a dB map: from 5 dB below its 1st percentile to its maximum, in steps of 5 dB."""
    vmin = 5.0 * math.floor(np.percentile(map_db, 1.0) / 5.0) - 5.0
    vmax = 5.0 * math.ceil(map_db.max() / 5.0)
    return vmin, vmax


def map_extent(shape, shape_high_res, range_res, velocity_res):
    """Extent of a map for imshow. Maps with fewer bins than the high-resolution map have larger bins."""
    return get_extent(
        range_res * shape_high_res[0] / shape[0], velocity_res * shape_high_res[1] / shape[1], shape[0], shape[1]
    )


def excluded_ranges(min_range_m, bin_width_m):
    """
    Upper end of the grayed-out ranges of a map with range bins of width bin_width_m: the lower edge of its first
    evaluated range bin (the first at >= min_range_m), or None without a minimum range.
    """
    if not min_range_m:
        return None
    return (first_evaluated_row(min_range_m, bin_width_m) + FIRST_RANGE_BIN - 0.5) * bin_width_m


def coincident_bins(high_res, shape):
    """
    The bins of the high-resolution map at the frequencies of the bins of a map of `shape` with fewer bins
    (a map without zero-padding): low-res. row i is range bin f (i + 1), i.e. high-res. row f (i + 1) - 1 (the DC
    bin is dropped), low-res. Doppler bin j is high-res. Doppler bin f j.
    """
    f_range, f_doppler = high_res.shape[0] // shape[0], high_res.shape[1] // shape[1]
    return high_res[f_range - 1 :: f_range, ::f_doppler]


def panel_names(panels):
    """File names of the panels: the experiment for super-resolved maps, else the map, unique."""
    names = [experiment if key == "super_res" else key for _, experiment, key in panels]
    return [
        f"{experiment}_{key}" if names.count(name) > 1 else name for name, (_, experiment, key) in zip(names, panels)
    ]


def make_example_figure(panels, root, directory, range_res, velocity_res, min_range_m):
    """
    Individual figures of the maps of the saved test examples, in <directory>/<index>/:
        <panel>.pdf              map (dB), common color scale of all panels of the example
        <panel>_difference.pdf   difference to the high-resolution map (not for the high-res. map)
        info.json                titles of the panels, color scale, LSD of each panel
    panels: list of (title, experiment or run, map), see experiments.FIGURES.
    """
    examples = [load_maps(root, experiment) for _, experiment, _ in panels]
    missing = sorted({experiment for (_, experiment, _), example in zip(panels, examples) if example is None})
    if missing:
        print(f"Figures in {directory} skipped: no saved examples of {', '.join(missing)}.")
        return
    # a panel whose map is not available (e.g. the zero-padded input without the zero-padded FFT run) is left out
    available = [key in example for (_, _, key), example in zip(panels, examples)]
    for (title, experiment, key), ok in zip(panels, available):
        if not ok:
            print(f"Panel '{title}' of {directory} left out: no map '{key}' for {experiment}.")
    panels = [panel for panel, ok in zip(panels, available) if ok]
    examples = [example for example, ok in zip(examples, available) if ok]
    indices = examples[0]["index"]
    if any(not np.array_equal(example["index"], indices) for example in examples):
        print(f"Figures in {directory} skipped: the runs have different saved examples.")
        return

    names = panel_names(panels)
    first_row = first_evaluated_row(min_range_m, range_res)
    for i, index in enumerate(indices):
        example_dir = os.path.join(directory, f"{int(index):04d}")
        high_res = to_db(examples[0]["high_res"][i])
        # color scale from the minimum range on (the antenna coupling below it is grayed out and would set the maximum)
        vmin, vmax = db_color_range(high_res[first_row:])
        info = {"index": int(index), "vmin_db": vmin, "vmax_db": vmax, "panels": []}
        for (title, experiment, key), name, example in zip(panels, names, examples):
            rd_map = to_db(example[key][i])
            extent = map_extent(rd_map.shape, high_res.shape, range_res, velocity_res)
            bin_width = range_res * high_res.shape[0] / rd_map.shape[0]  # range bin of this map
            grey = excluded_ranges(min_range_m, bin_width)
            save_map(os.path.join(example_dir, f"{name}.pdf"), rd_map, extent, vmin, vmax, "Power (dB)", min_range=grey)
            entry = {"file": f"{name}.pdf", "title": title, "experiment": experiment, "map": key}
            if key != "high_res":
                # a map with fewer bins is compared with the high-res. map at the same frequencies
                difference = rd_map - coincident_bins(high_res, rd_map.shape)
                path = os.path.join(example_dir, f"{name}_difference.pdf")
                save_map(path, difference, extent, -20.0, 20.0, "Difference (dB)", cmap="RdBu_r", min_range=grey)
                entry["difference_file"] = f"{name}_difference.pdf"
                # LSD as in the tables: log10 of the magnitudes (not dB), from the minimum range on
                rows = first_evaluated_row(min_range_m, bin_width)
                entry["lsd"] = float(np.sqrt(np.mean(difference[rows:] ** 2)) / 20.0)
            info["panels"].append(entry)
        save_json(os.path.join(example_dir, "info.json"), info)


# ------------------------------------------------------------------------------------------------------
# Detection
# ------------------------------------------------------------------------------------------------------


def make_detection_figure(root, out_dir, pfa):
    """
    detection/detection_rate.pdf: detected high-res. peaks over the SNR of the high-res. peak,
    detection/false_peaks.pdf: super-res. peaks without high-res. detection over their apparent SNR,
    info.json: design false-alarm rate. pfa: key of the false-alarm rate in detection.json.
    An experiment with several seeds is drawn as the mean of the rates of its evaluated seeds.
    """
    curves = []  # (color, label, results of the evaluated seeds)
    colors = colors_of([[experiment] for _, experiment in experiments.DETECTION_FIGURE])
    for color, (label, experiment) in zip(colors, experiments.DETECTION_FIGURE):
        runs = [experiment] if experiment in experiments.RUNS else experiments.run_ids_of(experiment)
        seeds = []
        for run in runs:
            detection = load_json(os.path.join(root, run, project.RESULTS_DIR, "detection.json"))
            if detection is None or pfa not in detection["rates_fa"]:
                continue
            if seeds and detection["snr_bin_edges_db"] != seeds[0]["snr_bin_edges_db"]:
                print(f"Detection figure: {run} left out, its SNR intervals differ from those of the other seeds.")
                continue
            seeds.append(detection)
        if seeds:
            curves.append((color, label, seeds))
    if not curves:
        return

    for name, total_key, part_key, x_label, y_label in (
        ("detection_rate", "hr_peaks", "hr_peaks_detected", "High-res. SNR (dB)", "Detected peaks (%)"),
        ("false_peaks", "sr_peaks", "sr_peaks_false", "Super-res. SNR (dB)", "False peaks (%)"),
    ):
        fig, ax = curve_figure()
        for color, label, seeds in curves:
            edges = seeds[0]["snr_bin_edges_db"]
            # the first and the last interval are open, they are plotted half an interval beside the edges
            centers = [edges[0] - 1.5, *[(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])], edges[-1] + 2.5]
            # numbers of peaks (seed, SNR interval)
            total = np.array([seed["rates_fa"][pfa][total_key] for seed in seeds], dtype=float)
            part = np.array([seed["rates_fa"][pfa][part_key] for seed in seeds], dtype=float)
            valid = total.mean(axis=0) >= 10  # rates of intervals with very few peaks are not meaningful
            # rate of each interval: mean over the seeds that have peaks in it
            rates = [np.mean(p[t > 0] / t[t > 0]) for p, t in zip(part[:, valid].T, total[:, valid].T)]
            ax.plot(np.array(centers)[valid], 100.0 * np.array(rates), "o-", ms=3, lw=1.0, color=color, label=label)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, lw=0.3)
        ax.set_ylim(-3, 103)
        add_legend(fig, ax)
        save(fig, os.path.join(out_dir, "detection", f"{name}.pdf"))
    save_json(os.path.join(out_dir, "detection", "info.json"), {"design_rate_fa": float(pfa)})


# ------------------------------------------------------------------------------------------------------
# Resolution test with injected point targets
# ------------------------------------------------------------------------------------------------------


AXIS_NAMES = {"range": "range", "doppler": "velocity"}


def make_resolution_figures(root, out_dir):
    """
    Probability of resolution of two injected targets over their separation in units of the resolution
    Delta_lr of the low-res. frame, one figure per axis of the separation and SNR:
    resolution/<name>/<range|velocity>_snr<snr>.pdf. Dotted: the targets alone without the measured frame.
    Shaded: standard deviation over the seeds.
    """
    from make_tables import mean_curve, resolution_methods

    for name in experiments.RESOLUTION:
        rows = resolution_methods(root, name)
        if not rows:
            continue
        directory = os.path.join(out_dir, "resolution", name)
        info = rows[0][3][0]
        snrs, seps = info["snr_db"], np.array(info["separations_low_res"])
        styles = {"high_res": dict(color="k"), "low_res": dict(color="0.55")}
        methods = [experiment for _, experiment, method, _ in rows if method == "super_res"]
        colors = dict(zip(methods, colors_of([[experiment] for experiment in methods])))
        for axis, unit, scale in (
            ("range", "cm", 100.0 * info["range_resolution_low_res_m"]),
            ("doppler", "m/s", info["velocity_resolution_low_res_mps"]),
        ):
            for i_snr, snr in enumerate(snrs):
                fig, ax = curve_figure(CURVE_AXES)
                for label, experiment, method, results in rows:
                    mean, std, n = mean_curve(results, axis, method)
                    style = styles.get(method)
                    if style is None:  # super-resolution methods
                        style = dict(color=colors[experiment], marker="o", ms=2.5)
                    ax.plot(seps, 100.0 * mean[i_snr], lw=1.0, label=label, **style)
                    if n > 1:
                        low, high = 100.0 * (mean[i_snr] - std[i_snr]), 100.0 * (mean[i_snr] + std[i_snr])
                        ax.fill_between(seps, low, high, color=style["color"], alpha=0.2, lw=0)
                for method in ("high_res", "low_res"):
                    if info["two_targets_noise_free"][axis].get(method):
                        curve, _, _ = mean_curve(rows[0][3], axis, method, noise_free=True)
                        label = "Target alone" if method == "high_res" else None
                        ax.plot(seps, 100.0 * curve, lw=0.8, ls=":", color=styles[method]["color"], label=label)
                ax.grid(True, lw=0.3)
                ax.set_ylim(-3, 103)
                ax.set_xlabel("Separation / $\\Delta_\\mathrm{lr}$")
                ax.set_ylabel("Resolved (%)")
                top = ax.secondary_xaxis("top", functions=(lambda x: x * scale, lambda x: x / scale))
                top.set_xlabel(f"{AXIS_NAMES[axis].capitalize()} separation ({unit})")
                add_legend(fig, ax)
                save(fig, os.path.join(directory, f"{AXIS_NAMES[axis]}_snr{snr:g}.pdf"))

        save_json(
            os.path.join(directory, "info.json"),
            {
                "snr_db_high_res": snrs,
                "snr_db_low_res": [snr - info["snr_loss_low_res_db"] for snr in snrs],
                "separations_low_res": list(seps),
                "range_resolution_low_res_m": info["range_resolution_low_res_m"],
                "velocity_resolution_low_res_mps": info["velocity_resolution_low_res_mps"],
                "methods": [label for label, _, _, _ in rows],
            },
        )


def load_resolution_examples(root, experiment):
    """resolution_examples.npz of the first seed of an experiment, or None."""
    path = results_file(root, experiment, "resolution_examples.npz")
    return dict(np.load(path)) if os.path.exists(path) else None


def make_resolution_map_figures(root, out_dir, snrs):
    """
    Maps around the injected targets (evaluation/resolution.py) as individual figures, in
    resolution_maps/<name>/example<k>/<case>/ with the case 'single', 'range_sep<s>' or 'velocity_sep<s>':
        high_res_alone.pdf, low_res_zero_padding_alone.pdf, low_res_no_zero_padding_alone.pdf
                                                  the targets alone, without the measured frame
        snr<snr>/high_res.pdf, low_res_zero_padding.pdf, low_res_no_zero_padding.pdf
                                                  high-res. and low-res. map (both inputs) with the targets
        snr<snr>/<experiment>.pdf                 super-resolved map of each method of experiments.RESOLUTION
        info.json                                 positions of the targets, position of the test example
    snrs: SNRs (dB, high-res.) of the maps with the targets. The red crosses mark the (apparent) positions of the
    targets.
    """

    def save_relative(path, crop_db, extent, **kwargs):
        """Map relative to its own maximum, colorbar from -30 to 0 dB."""
        save_map(path, crop_db - crop_db.max(), extent, -30.0, 0.0, "Rel. power (dB)", **kwargs)

    for name, methods in experiments.RESOLUTION.items():
        # the high-res. and the zero-padded low-res. map from the first experiment that has them
        reference = None
        for experiment in [experiments.RESOLUTION_REFERENCE[name], *[e for _, e in methods]]:
            data = load_resolution_examples(root, experiment)
            if data is not None and np.any(data["method"] == "low_res"):
                reference = data
                break
        if reference is None:
            continue
        sources = [  # (file name, examples, method)
            ("high_res", reference, "high_res"),
            ("low_res_zero_padding", reference, "low_res"),
            ("high_res_alone", reference, "high_res_alone"),
            ("low_res_zero_padding_alone", reference, "low_res_alone"),
        ]
        for _, experiment in methods:
            data = load_resolution_examples(root, experiment)
            if data is None:
                continue
            if not np.array_equal(np.unique(data["test_position"]), np.unique(reference["test_position"])):
                print(f"Resolution maps of '{experiment}' skipped: other test examples than the reference.")
                continue
            sources.append((experiment, data, "super_res"))

        # row r, column d of the (high-res. grid of the) map: range (r + r_0) dr, velocity (d - d_0) dv
        f = int(reference["factor"])
        dr, dv = float(reference["range_bin_m"]), float(reference["velocity_bin_mps"])
        r_0, d_0 = int(reference["first_range_bin"]), int(reference["doppler_zero"])

        def extent(rows, columns, half_width):
            """imshow extent of the bins from rows[0] to rows[-1] and columns[0] to columns[-1] of the map."""
            return [
                (columns[0] - d_0 - half_width) * dv,
                (columns[-1] - d_0 + half_width) * dv,
                (rows[0] + r_0 - half_width) * dr,
                (rows[-1] + r_0 + half_width) * dr,
            ]

        directory = os.path.join(out_dir, "resolution_maps", name)
        keys = zip(reference["example"], reference["kind"], reference["separation"])
        cases = sorted({(int(example), str(kind), float(sep)) for example, kind, sep in keys})
        for example, kind, sep in cases:
            case = "single" if kind == "single" else f"{AXIS_NAMES[kind]}_sep{sep:g}"
            case_dir = os.path.join(directory, f"example{example}", case)
            targets_info = None
            for file_name, data, method in sources:
                entries = np.nonzero(
                    (data["example"] == example)
                    & (data["kind"] == kind)
                    & np.isclose(data["separation"], sep)
                    & (data["method"] == method)
                )[0]
                for i in entries:
                    snr = float(data["snr_db"][i])
                    alone = np.isnan(snr)  # the targets alone, without the measured frame
                    if not alone and not np.any(np.isclose(snr, snrs)):
                        continue
                    crop = data["maps"][i]  # dB
                    (o_r, o_d), (height, width) = data["origin"][i], crop.shape
                    rows, columns = o_r + np.arange(height), o_d + np.arange(width)  # in the whole map
                    crop_extent = extent(rows, columns, 0.5)
                    targets = data["targets"][i]  # (row, column) in the whole map, NaN without a second target
                    targets = targets[~np.isnan(targets[:, 0])]
                    markers = np.stack([(targets[:, 1] - d_0) * dv, (targets[:, 0] + r_0) * dr], axis=1)
                    path = os.path.join(case_dir, "" if alone else f"snr{snr:g}", f"{file_name}.pdf")
                    save_relative(path, crop, crop_extent, markers=markers)
                    if method in ("low_res", "low_res_alone"):
                        # without zero-padding: the bins of the low-res. frame, i.e. the bins of the zero-padded
                        # map whose range bin (row + r_0) and Doppler bin (column) are divisible by f, each f
                        # high-res. bins wide, shown on the same part of the map
                        sel_r, sel_d = np.nonzero((rows + r_0) % f == 0)[0], np.nonzero(columns % f == 0)[0]
                        no_padding = file_name.replace("low_res_zero_padding", "low_res_no_zero_padding")
                        path = os.path.join(os.path.dirname(path), f"{no_padding}.pdf")
                        low_res_extent = extent(rows[sel_r], columns[sel_d], f / 2)
                        save_relative(
                            path, crop[np.ix_(sel_r, sel_d)], low_res_extent, markers=markers, view=crop_extent
                        )
                    if targets_info is None:
                        targets_info = {
                            "test_position": int(data["test_position"][i]),
                            "separation_low_res": sep,
                            "targets_range_m": [float(x) for x in markers[:, 1]],
                            "targets_velocity_mps": [float(x) for x in markers[:, 0]],
                        }
            if targets_info is not None:
                save_json(os.path.join(case_dir, "info.json"), targets_info)


# ------------------------------------------------------------------------------------------------------
# Quality over computational cost
# ------------------------------------------------------------------------------------------------------


def make_size_figure(root, out_dir, pfa):
    """
    LSD, detection rate and false peaks over the floating-point operations for the model families of
    experiments.SIZE_FIGURE. Each point is the mean over the seeds of an experiment, the error bars
    show the standard deviation. The number of parameters is written beside each point.
    """

    def load(experiment):
        """Array (evaluated seed, [LSD, detection rate, false-peak rate, G operations, M parameters])."""
        values = []
        for run in experiments.run_ids_of(experiment):
            results_dir = os.path.join(root, run, project.RESULTS_DIR)
            metrics, detection, cost = [
                load_json(os.path.join(results_dir, f"{name}.json")) for name in ("metrics", "detection", "cost")
            ]
            if metrics is None or cost is None or not project.has_complete_results(os.path.join(root, run)):
                continue
            if cost.get("flops") is None:  # the operations could not be counted (evaluation/cost.py)
                print(f"Size figure: {run} left out, no operation count in cost.json.")
                continue
            # a missing detection rate or false-peak rate leaves out only this value, not the whole seed
            rates = (detection or {}).get("rates_fa", {}).get(pfa, {})
            percent = [
                np.nan if rates.get(key) is None else 100.0 * rates[key]
                for key in ("detection_rate", "false_peak_rate")
            ]
            values.append((metrics["metrics"]["lsd"], *percent, cost["flops"] / 1e9, cost["parameters"] / 1e6))
        return np.array(values, dtype=float).reshape(-1, 5)

    families = []  # (color, label, values of each experiment, sorted by the operations)
    colors = colors_of(experiments.SIZE_FIGURE.values())
    for color, (label, experiment_names) in zip(colors, experiments.SIZE_FIGURE.items()):
        points = [values for values in (load(name) for name in experiment_names) if len(values)]
        if points:
            families.append((color, label, sorted(points, key=lambda values: values[:, 3].mean())))
    if not families:
        return

    directory = os.path.join(out_dir, "size")
    y_labels = {"lsd": "LSD", "detection_rate": "Detected peaks (%)", "false_peaks": "False peaks (%)"}
    for i, (name, y_label) in enumerate(y_labels.items()):  # column i of the values
        fig, ax = curve_figure()
        for color, label, points in families:
            flops = [values[:, 3].mean() for values in points]
            finite = [values[np.isfinite(values[:, i]), i] for values in points]
            mean = [v.mean() if len(v) else np.nan for v in finite]
            std = [v.std(ddof=1) if len(v) > 1 else 0.0 for v in finite]
            ax.errorbar(flops, mean, yerr=std, marker="o", ms=3, lw=1.0, capsize=2, color=color, label=label)
            for x, y, values in zip(flops, mean, points):
                if np.isfinite(y):
                    text = f"{values[:, 4].mean():.2g} M"
                    ax.annotate(text, (x, y), textcoords="offset points", xytext=(3, 3), fontsize=6, color=color)
        ax.set_xscale("log")
        ax.set_xlabel("Operations per map (G)")
        ax.set_ylabel(y_label)
        ax.grid(True, which="both", lw=0.3)
        ax.margins(x=0.2, y=0.15)  # room for the numbers of parameters beside and above the points
        add_legend(fig, ax)
        save(fig, os.path.join(directory, f"{name}.pdf"))
    save_json(os.path.join(directory, "info.json"), {"design_rate_fa": float(pfa), "annotation": "parameters (M)"})


# ------------------------------------------------------------------------------------------------------
# Representations and CFAR masks
# ------------------------------------------------------------------------------------------------------


# representations of the magnitudes |X| of a map: |X|^gamma (power law) and log10 |X| (gamma None)
REPRESENTATIONS = [
    ("gamma2", 2.0, "Square law, $\\gamma = 2$"),
    ("gamma1", 1.0, "Linear scale, $\\gamma = 1$"),
    ("gamma0.5", 0.5, "Square root, $\\gamma = 0.5$"),
    ("gamma0.3", 0.3, "Power law, $\\gamma = 0.3$"),
    ("gamma0.1", 0.1, "Power law, $\\gamma = 0.1$"),
    ("log10", None, "Logarithm, $\\log_{10}$"),
]


def make_representation_figure(root, out_dir, range_res, velocity_res, min_range_m):
    """
    The zero-padded low-res. map (the input of R0) of the saved test examples in the representations of
    REPRESENTATIONS (log10 |X|: the representation of the data, compression_type = 'log10'), in
    representations/<index>/<name>.pdf, and info.json (titles). The magnitudes are in the units of the data (ADC
    units after the windowed FFTs). The color scale of each map extends from the 1st percentile to the maximum
    from the minimum range on, so that it shows the dynamic range of the representation.
    """
    maps = load_maps(root, ZERO_PADDED_INPUT[2])
    if maps is None or "low_res_zero_padding" not in maps:
        print("Representation figures skipped: no saved examples of the zero-padded FFT run.")
        return
    first_row = first_evaluated_row(min_range_m, range_res)
    grey = excluded_ranges(min_range_m, range_res)
    for i, index in enumerate(maps["index"]):
        magnitude = maps["low_res_zero_padding"][i].astype(np.float64)
        extent = map_extent(magnitude.shape, magnitude.shape, range_res, velocity_res)
        directory = os.path.join(out_dir, "representations", f"{int(index):04d}")
        titles = {}
        for name, gamma, title in REPRESENTATIONS:
            if gamma is None:
                values, label = np.log10(np.maximum(magnitude, 1e-12)), "$\\log_{10} |X|$"
            else:
                values, label = magnitude**gamma, "$|X|$" if gamma == 1.0 else f"$|X|^{{{gamma:g}}}$"
            evaluated = values[first_row:]
            vmin, vmax = float(np.percentile(evaluated, 1.0)), float(evaluated.max())
            save_map(os.path.join(directory, f"{name}.pdf"), values, extent, vmin, vmax, label, min_range=grey)
            titles[f"{name}.pdf"] = title
        save_json(
            os.path.join(directory, "info.json"),
            {
                "index": int(index),
                "map": "zero-padded low-res. map, input of R0",
                "titles": titles,
                "min_range_m": min_range_m,
            },
        )


def make_cfar_mask_figure(root, out_dir, range_res, velocity_res, min_range_m):
    """
    cfar_masks/: soft CA-CFAR masks with the thresholds t1, t2, t3 and the hard mask for one high-resolution map.
    As in LossWrapper, the masks are computed on the map from the minimum range on; the ranges below are grayed out.
    """
    examples = load_examples(root, "r0") or load_examples(root, "zpfft")
    if examples is None:
        return

    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import tensorflow as tf

    from cfar import get_ca_cfar_fn

    i = len(examples["index"]) // 2
    high_res = examples["high_res"][i]
    first_row = first_evaluated_row(min_range_m, range_res)
    amplitude = tf.constant(high_res[np.newaxis, first_row:, :, np.newaxis])
    rate_fa = 1e-2
    cells = dict(guard_cells=(2, 2), training_cells=(5, 5), rate_fa=rate_fa)

    def mask(mask_type, **kwargs):
        values = get_ca_cfar_fn(mask_type, **cells, **kwargs)(amplitude)[0, :, :, 0].numpy()
        return np.pad(values, ((first_row, 0), (0, 0)), constant_values=np.nan)  # not computed below the minimum range

    panels = [
        ("soft_t1_xi1", "Soft mask, $t^1$, $\\xi=1$", mask("soft", k_sigmoid=1.0, variant=1)),
        ("soft_t2_xi1", "Soft mask, $t^2$, $\\xi=1$", mask("soft", k_sigmoid=1.0, variant=2)),
        ("soft_t3_xi1", "Soft mask, $t^3$, $\\xi=1$", mask("soft", k_sigmoid=1.0, variant=3)),
        ("soft_t3_xi10", "Soft mask, $t^3$, $\\xi=10$", mask("soft", k_sigmoid=10.0, variant=3)),
        ("hard", "Hard mask", mask("hard")),
    ]
    extent = map_extent(high_res.shape, high_res.shape, range_res, velocity_res)
    directory = os.path.join(out_dir, "cfar_masks")

    high_res_db = to_db(high_res)
    vmin, vmax = db_color_range(high_res_db[first_row:])
    grey = excluded_ranges(min_range_m, range_res)
    save_map(os.path.join(directory, "high_res.pdf"), high_res_db, extent, vmin, vmax, "Power (dB)", min_range=grey)
    titles = {"high_res.pdf": "High-res. map"}
    for name, title, values in panels:
        path = os.path.join(directory, f"{name}.pdf")
        save_map(path, values, extent, 0.0, 1.0, "Target probability", cmap="gray_r", min_range=grey)
        titles[f"{name}.pdf"] = title
    save_json(
        os.path.join(directory, "info.json"),
        {"titles": titles, "rate_fa": rate_fa, "min_range_m": min_range_m, **cells},
    )


def main():
    kinds = ["training", "examples", "runs", "representations", "detection", "resolution", "size", "cfar"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use the dummy runs")
    parser.add_argument("--epochs", type=int, help="use the runs of scripts/run.sh --epochs N")
    parser.add_argument(
        "--pfa", type=float, default=1e-4, help="design false-alarm rate of the detection and size figures"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=kinds,
        default=kinds,
        help="kinds of figures to create (default: all); 'examples': the example maps of the paper, 'runs': the "
        "maps of every run (slow)",
    )
    parser.add_argument(
        "--map_size",
        type=float,
        nargs=2,
        default=DEFAULT_MAP_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="size of each map figure in inches, incl. colorbar and labels "
        f"(default: {DEFAULT_MAP_SIZE[0]:g} {DEFAULT_MAP_SIZE[1]:g})",
    )
    parser.add_argument(
        "--curve_size",
        type=float,
        nargs=2,
        default=DEFAULT_CURVE_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="size of each curve figure in inches without the legend, which is added on the right "
        f"(default: {DEFAULT_CURVE_SIZE[0]:g} {DEFAULT_CURVE_SIZE[1]:g})",
    )
    parser.add_argument(
        "--font_size",
        type=float,
        default=DEFAULT_FONT_SIZE,
        help="font size of the axis and colorbar labels in pt, tick labels and legends 1 pt smaller "
        f"(default: {DEFAULT_FONT_SIZE:g})",
    )
    parser.add_argument(
        "--map_snr",
        type=float,
        nargs="+",
        default=[20.0],
        help="SNR values (dB, high-res.) of the maps with injected targets (default: 20; saved: 10 15 20 30)",
    )
    args = parser.parse_args()
    set_layout(tuple(args.map_size), tuple(args.curve_size), args.font_size)

    os.chdir(project.REPO_ROOT)
    root = project.output_root(args.dummy, args.epochs)
    out_dir = os.path.join(project.paper_dir(args.dummy, args.epochs), "figures")
    pfa = f"{args.pfa:.0e}"  # key of the false-alarm rate in detection.json

    # radar parameters for the axes
    gin.parse_config_file(project.CONFIG_FILE, skip_unknown=True)
    range_res, velocity_res = resolution_calculation()
    min_range_m = gin.query_parameter("%min_range_m")  # grayed out in the maps

    if "training" in args.only:
        make_training_figures(root, out_dir)
    if "examples" in args.only:
        for name, panels in experiments.FIGURES.items():
            make_example_figure(
                panels, root, os.path.join(out_dir, "examples", name), range_res, velocity_res, min_range_m
            )
    if "runs" in args.only:
        for run in experiments.RUNS:
            panels = [
                ("Low-res., no zero-padding", run, "low_res_no_zero_padding"),
                ("Low-res., zero-padding", run, "low_res_zero_padding"),
                ("Super-res.", run, "super_res"),
                ("High-res.", run, "high_res"),
            ]
            make_example_figure(panels, root, os.path.join(out_dir, "runs", run), range_res, velocity_res, min_range_m)
    if "detection" in args.only:
        make_detection_figure(root, out_dir, pfa)
    if "resolution" in args.only:
        make_resolution_figures(root, out_dir)
        make_resolution_map_figures(root, out_dir, args.map_snr)
    if "size" in args.only:
        make_size_figure(root, out_dir, pfa)
    if "representations" in args.only:
        make_representation_figure(root, out_dir, range_res, velocity_res, min_range_m)
    if "cfar" in args.only:
        make_cfar_mask_figure(root, out_dir, range_res, velocity_res, min_range_m)
    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()
