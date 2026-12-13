"""
Generate LaTeX and CSV tables from evaluated runs.

    python scripts/make_tables.py [--dummy] [--epochs N] [--pfa 1e-4]

Tables go to paper/tables/ (paper_dummy/tables/ with --dummy). Each experiment table
reports means and standard deviations across seeds. LaTeX tables use booktabs, highlight
the best values in bold and mark missing results with "--".

If pdflatex is available, the script also builds tables.pdf. See "Outputs" in README.md.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments
from utils import project
from utils.history import History, read_train_state

REFERENCE = "r0"
REFERENCE_X4 = "r0_x4"  # reference of the comparison for factor 4


class Column:
    def __init__(self, header, value, fmt, best=None, spread=True):
        """
        Args:
            header: LaTeX header of the column
            value: function (results of a run, key of the false-alarm rate) -> value
            fmt: format string of the value
            best: 'min', 'max', 'zero' (closest to zero) or None (no best value)
            spread: show the standard deviation over the seeds (False for the computational cost)
        """
        self.header = header
        self.value = value
        self.fmt = fmt
        self.best = best
        self.spread = spread


def _metric(key):
    return lambda run, pfa: run["metrics"][key]


def _detection(key):
    return lambda run, pfa: 100.0 * run["detection"]["rates_fa"][pfa][key]


def _cost(key, scale=1.0):
    return lambda run, pfa: scale * run["cost"][key]


# columns of the tables in experiments.py
COLUMNS = {
    "rmse": Column("RMSE $\\downarrow$", _metric("rmse_lin"), "{:.4f}", "min"),
    "nmse": Column("NMSE (dB) $\\downarrow$", _metric("nmse_db"), "{:.2f}", "min"),
    "lsd": Column("LSD $\\downarrow$", _metric("lsd"), "{:.4f}", "min"),
    "wlsd": Column("wLSD $\\downarrow$", _metric("wlsd"), "{:.4f}", "min"),
    "offset": Column("Level (dB)", _metric("level_offset_db"), "{:+.2f}", "zero"),
    "iou2": Column("IoU$_{10^{-2}}$ $\\uparrow$", _metric("iou_pfa_1e-2"), "{:.4f}", "max"),
    "iou3": Column("IoU$_{10^{-3}}$ $\\uparrow$", _metric("iou_pfa_1e-3"), "{:.4f}", "max"),
    "pd": Column("$P_\\mathrm{D}$ (\\%) $\\uparrow$", _detection("detection_rate"), "{:.1f}", "max"),
    "fp": Column("False peaks (\\%) $\\downarrow$", _detection("false_peak_rate"), "{:.1f}", "min"),
    "params": Column("Param. (M)", _cost("parameters", 1e-6), "{:.3f}", spread=False),
    "flops": Column("FLOPs (G)", _cost("flops", 1e-9), "{:.1f}", spread=False),
    "time": Column("Time (ms)", _cost("latency_ms_mean"), "{:.1f}", spread=False),
    "mem": Column("Mem. (MB)", _cost("peak_memory_mb"), "{:.0f}", spread=False),
}


# ------------------------------------------------------------------------------------------------------
# Loading of the results
# ------------------------------------------------------------------------------------------------------


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_per_example(run_dir):
    """Returns the per-example results as dict: column -> list of values (floats for the metrics)."""
    path = os.path.join(run_dir, project.RESULTS_DIR, "per_example.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {key: [row[key] for row in rows] for key in rows[0]}
    for key in table:
        if key not in ("location", "environment"):
            table[key] = np.array([float(value) for value in table[key]])
    return table


def load_run(root, run):
    """Results of a run, or None if the run is not evaluated."""
    results_dir = os.path.join(root, run, project.RESULTS_DIR)
    metrics = load_json(os.path.join(results_dir, "metrics.json"))
    if metrics is None:
        return None
    if not project.has_complete_results(os.path.join(root, run)):
        print(f"Warning: the evaluation of {run} is running or was interrupted, the run is left out.")
        return None
    return {
        "run": run,
        "metrics": metrics["metrics"],
        "detection": load_json(os.path.join(results_dir, "detection.json")),
        "cost": load_json(os.path.join(results_dir, "cost.json")),
    }


def load_experiment(root, name):
    """Results of all evaluated seeds of an experiment."""
    runs = [load_run(root, run) for run in experiments.run_ids_of(name)]
    return [run for run in runs if run is not None]


def statistics(runs, column, pfa):
    """Mean, standard deviation and number of the values of a column over the seeds, or None."""
    values = []
    for run in runs:
        try:
            value = column.value(run, pfa)
        except (KeyError, TypeError):
            value = None
        if value is not None and math.isfinite(value):
            values.append(value)
    if not values:
        return None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None, len(values)


# ------------------------------------------------------------------------------------------------------
# Writing of the tables
# ------------------------------------------------------------------------------------------------------


def seeds_note(n, planned):
    """superscript with the number of runs if fewer than planned were evaluated (missing or diverged seeds)"""
    return f"$^{{(n={n})}}$" if n < planned else ""


SEEDS_CAPTION = " $(n=\\dots)$: number of training runs if fewer than planned (missing or non-finite results)."


def section_title(text, num_columns):
    """table row with the title of a section"""
    return f"\\multicolumn{{{num_columns}}}{{l}}{{\\textit{{{text}}}}} \\\\"


def format_cell(stats, column, bold, planned):
    """mean (bold if best), the standard deviation over the seeds if there are several and column.spread"""
    if stats is None:
        return "--"
    mean, std, n = stats
    text = column.fmt.format(mean)
    if bold:
        text = f"\\textbf{{{text}}}"
    if std is not None and column.spread:
        text += f"\\,$\\pm$\\,{column.fmt.replace('+', '').format(std)}"
    return text + seeds_note(n, planned)


def best_rows(column, stats_per_row):
    """Rows (keys of the dict stats_per_row) with the best value of a column, after rounding as in the table."""
    if column.best is None:
        return set()
    means = {i: float(column.fmt.format(stats[0])) for i, stats in stats_per_row.items() if stats is not None}
    if len(means) < 2:
        return set()
    if column.best == "min":
        best = min(means.values())
    elif column.best == "max":
        best = max(means.values())
    else:  # 'zero': closest to zero, +x and -x are equally good
        best = min(abs(mean) for mean in means.values())
        return {i for i, mean in means.items() if abs(mean) == best}
    return {i for i, mean in means.items() if mean == best}


def write_latex(path, caption, label, header, body_lines, num_columns, alignment):
    environment = "table*" if num_columns > 7 else "table"
    lines = [
        "% Generated by scripts/make_tables.py, do not edit.",
        f"\\begin{{{environment}}}[t]",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\centering",
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *body_lines,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\end{{{environment}}}",
        "",
    ]
    with open(path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_csv(path, header, rows):
    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def make_table(name, spec, root, out_dir, pfa):
    columns = [COLUMNS[key] for key in spec["columns"]]
    num_labels = len(spec["label_columns"])
    num_columns = num_labels + len(columns)

    # rows with an experiment, and their indices in each section (a string starts a new section); the best values
    # are marked in each section if the table asks for it (e.g. factor 2 and factor 4), else in the whole table
    rows, sections = [], [[]]
    for row in spec["rows"]:
        if not isinstance(row, str):
            sections[-1].append(len(rows))
            rows.append(row)
        elif spec.get("best_per_section"):
            sections.append([])
    stats = [
        [statistics(load_experiment(root, experiment), column, pfa) for column in columns] for _, experiment in rows
    ]
    best = [set() for _ in columns]
    for section in sections:
        for i, column in enumerate(columns):
            best[i] |= best_rows(column, {k: stats[k][i] for k in section})

    body, csv_rows, i_row = [], [], 0
    for row in spec["rows"]:
        if isinstance(row, str):
            if body:
                body.append("\\midrule")
            body.append(section_title(row, num_columns))
            continue
        labels, experiment = row
        planned = len(experiments.seeds_of(experiment))
        cells = [format_cell(stats[i_row][i], column, i_row in best[i], planned) for i, column in enumerate(columns)]
        body.append(" & ".join([*labels, *cells]) + " \\\\")
        # mean, std and n of each column, None and n = 0 without results
        csv_rows.append([experiment, *labels, *[value for s in stats[i_row] for value in (s or (None, None, 0))]])
        i_row += 1

    caption = spec["caption"]
    if "pd" in spec["columns"] or "fp" in spec["columns"]:
        exponent = int(round(math.log10(float(pfa))))
        caption += (
            f" $P_\\mathrm{{D}}$ and false peaks: CA-CFAR detections with respect to the high-resolution map "
            f"for $P_{{FA}}=10^{{{exponent}}}$."
        )
    if any(len(experiments.seeds_of(experiment)) > 1 for _, experiment in rows):
        caption += " Values with $\\pm$ are the mean and the standard deviation over several training runs."
    if any("$^{(n=" in line for line in body):
        caption += SEEDS_CAPTION
    header = " & ".join([*spec["label_columns"], *[column.header for column in columns]])
    alignment = "l" * num_labels + "r" * len(columns)
    write_latex(os.path.join(out_dir, f"{name}.tex"), caption, f"tab:{name}", header, body, num_columns, alignment)
    csv_header = [f"{key}_{s}" for key in spec["columns"] for s in ("mean", "std", "n")]
    write_csv(os.path.join(out_dir, f"{name}.csv"), ["experiment", *spec["label_columns"], *csv_header], csv_rows)


def format_rate(value):
    """LaTeX notation of a rate, e.g. 1.4e-3 -> $1.4\\cdot10^{-3}$."""
    if value is None:
        return "--"
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(value))
    mantissa = value / 10**exponent
    if abs(mantissa - 1) < 0.05:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa:.1f}\\cdot10^{{{exponent}}}$"


def make_detection_table(root, out_dir):
    """Detection-oriented evaluation for all design false-alarm rates."""

    def mean(runs, pfa, key):
        values = [run["detection"]["rates_fa"][pfa][key] for run in runs]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    def fmt(value, template="{:.1f}", scale=1.0):
        return "--" if value is None else template.format(scale * value)

    header = [
        "Method",
        "Design $P_{FA}$",
        "$P_{FA}$ (hr)",
        "$P_{FA}$ (sr)",
        "$P_\\mathrm{D}$ (\\%)",
        "False peaks (\\%)",
        "False peaks/map",
    ]
    keys = [
        "empirical_rate_fa_hr",
        "empirical_rate_fa_sr",
        "detection_rate",
        "false_peak_rate",
        "false_peaks_per_map",
    ]
    body, csv_rows, region = [], [], None
    for label, experiment in experiments.DETECTION_TABLE:
        runs = [run for run in load_experiment(root, experiment) if run["detection"] is not None]
        if not runs:
            continue
        region, rates_fa = runs[0]["detection"]["noise_region"], runs[0]["detection"]["rates_fa"]
        if body:
            body.append("\\midrule")
        for i, pfa in enumerate(rates_fa):
            values = [mean(runs, pfa, key) for key in keys]
            cells = [
                label if i == 0 else "",
                format_rate(rates_fa[pfa]["design_rate_fa"]),
                format_rate(values[0]),
                format_rate(values[1]),
                fmt(values[2], scale=100.0),
                fmt(values[3], scale=100.0),
                fmt(values[4], "{:.2f}"),
            ]
            body.append(" & ".join(cells) + " \\\\")
            csv_rows.append([experiment, pfa, *values])

    if not body:
        return
    caption = (
        "Detection-oriented evaluation with CA-CFAR for different design false-alarm rates $P_{FA}$. "
        "The detections in the high-resolution (hr) map are the reference for the super-resolved (sr) map. "
        f"The empirical $P_{{FA}}$ is measured in the region with range $\\geq$ {region['range_min_m']:g}\\,m and "
        f"$|v| \\geq$ {region['velocity_min_mps']:g}\\,m/s, which is assumed to be free of targets "
        f"({region['num_bins']} bins). $P_\\mathrm{{D}}$: hr peaks that are detected in the sr map. "
        "False peaks: sr peaks without hr detection."
    )
    path = os.path.join(out_dir, "detection.tex")
    write_latex(path, caption, "tab:detection", " & ".join(header), body, len(header), "l" + "r" * 6)
    write_csv(os.path.join(out_dir, "detection.csv"), ["experiment", "design_rate_fa", *keys], csv_rows)


def load_resolution(root, experiment):
    """resolution.json of all evaluated seeds of an experiment."""
    runs = experiments.run_ids_of(experiment)
    results = [load_json(os.path.join(root, run, project.RESULTS_DIR, "resolution.json")) for run in runs]
    return [result for result in results if result is not None]


def resolution_methods(root, name):
    """
    Methods of a resolution table or figure: list of (label, experiment, method key, results of the seeds).
    The high-res. and the zero-padded low-res. map come first, from the reference experiment (or from the
    first experiment whose results contain them).
    """
    rows = []
    candidates = [experiments.RESOLUTION_REFERENCE[name], *[e for _, e in experiments.RESOLUTION[name]]]
    for experiment in candidates:
        results = load_resolution(root, experiment)
        if results and "low_res" in results[0]["methods"]:
            rows.append(("High-res.", experiment, "high_res", results[:1]))
            rows.append(("Zero-padded FFT (low-res.)", experiment, "low_res", results[:1]))
            break
    for label, experiment in experiments.RESOLUTION[name]:
        results = load_resolution(root, experiment)
        if results:
            rows.append((label, experiment, "super_res", results))
    return rows


def separation_at(probabilities, separations, level=0.5):
    """
    Smallest separation at which the probability of resolution reaches `level` (linear interpolation),
    as (value, relation): relation '' if found, '<=' if already the smallest separation reaches it, '>' if
    no separation reaches it.
    """
    p = [np.nan if value is None else value for value in probabilities]
    if p[0] >= level:
        return separations[0], "<="
    for i in range(1, len(p)):
        if p[i] >= level:
            t = (level - p[i - 1]) / (p[i] - p[i - 1])
            return separations[i - 1] + t * (separations[i] - separations[i - 1]), ""
    return separations[-1], ">"


def mean_curve(results, axis, method, noise_free=False):
    """
    Mean and standard deviation over the seeds of the probability of resolution, arrays [snr][separation]
    (noise-free: [separation]), and the number of seeds.
    """
    key = "two_targets_noise_free" if noise_free else "two_targets"
    values = np.array(
        [np.array(r[key][axis][method]["probability_resolution"], dtype=object) for r in results], dtype=object
    )
    # "== None" compares each element of the array (missing values); "is None" would test the array itself
    values = np.where(values == None, np.nan, values).astype(float)
    # standard deviation over the seeds with ddof = 1 as in the other tables (0 for a single run)
    with warnings.catch_warnings():  # separations with a single finite value get no standard deviation (nan)
        warnings.simplefilter("ignore", RuntimeWarning)
        std = np.nanstd(values, axis=0, ddof=1) if len(results) > 1 else np.zeros(values.shape[1:])
    return np.nanmean(values, axis=0), std, len(results)


# columns of the resolution tables per axis: keys of the 3 dB width and of the RMSE of a single target, and (scale,
# format) of the width, of the separation s50 and of the RMSE (range: cm, cm, mm; velocity: m/s)
RESOLUTION_AXES = (
    ("range", "width_3db_range_m", "range_error_rmse_m", (100.0, "{:.1f}"), (100.0, "{:.1f}"), (1000.0, "{:.1f}")),
    ("doppler", "width_3db_velocity_mps", "velocity_error_rmse_mps", (1.0, "{:.3f}"), (1.0, "{:.2f}"), (1.0, "{:.3f}")),
)


def format_seeds(values, template, scale, planned=1):
    """mean +- standard deviation of the finite values of the seeds, with the note on missing seeds"""
    values = [scale * v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return "--"
    note = seeds_note(len(values), planned)
    if len(values) == 1:
        return template.format(values[0]) + note
    mean, std = float(np.mean(values)), float(np.std(values, ddof=1))
    return template.format(mean) + " $\\pm$ " + template.format(std) + note


def resolution_line(label, single, curves, separations, planned=1):
    """
    Row of a resolution table. single: single-target results of the seeds, curves and separations: axis ->
    probability of resolution and separation (m or m/s) for each separation.
    """
    cells = [label, format_seeds([x["found_rate"] for x in single], "{:.0f}", 100.0, planned)]
    for axis, key_w, key_e, (scale_w, fmt_w), (scale_s, fmt_s), (scale_e, fmt_e) in RESOLUTION_AXES:
        value, relation = separation_at(curves[axis], separations[axis])
        cells += [
            format_seeds([x[key_w] for x in single], fmt_w, scale_w, planned),
            {"": "", "<=": "$\\leq$", ">": "$>$"}[relation] + fmt_s.format(scale_s * value),
            format_seeds([x[key_e] for x in single], fmt_e, scale_e, planned),
        ]
    return " & ".join(cells) + " \\\\"


def make_resolution_tables(root, out_dir):
    """Resolution test with injected point targets, see evaluation/resolution.py."""
    header = [
        "Method",
        "$P_\\mathrm{f}$ (\\%)",
        "$w_r$ (cm)",
        "$s_{50,r}$ (cm)",
        "RMSE$_r$ (mm)",
        "$w_v$ (m/s)",
        "$s_{50,v}$ (m/s)",
        "RMSE$_v$ (m/s)",
    ]
    for name in experiments.RESOLUTION:
        rows = resolution_methods(root, name)
        if not rows:
            continue
        info = rows[0][3][0]
        sep_m = {"range": info["separations_range_m"], "doppler": info["separations_velocity_mps"]}
        loss = info["snr_loss_low_res_db"]
        # mean, standard deviation and number of seeds of the probability of resolution of each row, per axis
        curves = [{axis: mean_curve(results, axis, method) for axis in sep_m} for _, _, method, results in rows]

        body, csv_single, csv_curves = [], [], []
        for i_snr, snr in enumerate(info["snr_db"]):
            if body:
                body.append("\\midrule")
            body.append(section_title(f"SNR {snr:g}\\,dB (high-res.), {snr - loss:.0f}\\,dB (low-res.)", len(header)))
            for (label, experiment, method, results), row_curves in zip(rows, curves):
                single = [r["single_target"][method][i_snr] for r in results]
                planned = len(experiments.seeds_of(experiment)) if method == "super_res" else 1
                means = {axis: mean[i_snr] for axis, (mean, _, _) in row_curves.items()}
                body.append(resolution_line(label, single, means, sep_m, planned))
                for x, r in zip(single, results):
                    csv_single.append([experiment, r["run_name"], method, snr, *[x[k] for k in sorted(x)]])
                for axis, (mean, std, n) in row_curves.items():
                    for j, sep in enumerate(info["separations_low_res"]):
                        csv_curves.append(
                            [experiment, method, axis, snr, sep, sep_m[axis][j], mean[i_snr][j], std[i_snr][j], n]
                        )

        # target alone, without the measured frame (high-res. and zero-padded low-res. map, the first two rows)
        if info.get("single_target_noise_free"):
            body.append("\\midrule")
            body.append(section_title("Target alone (no measured background)", len(header)))
            for label, _, method, _ in rows[:2]:
                free = {axis: info["two_targets_noise_free"][axis][method]["probability_resolution"] for axis in sep_m}
                body.append(resolution_line(label, [info["single_target_noise_free"][method]], free, sep_m))

        rise = ""
        if info.get("min_rise_db") is not None:
            rise = (
                f" In both tests a maximum counts only if it is more than {info['min_rise_db']:g}\\,dB above the "
                "map of the frame without the targets."
            )
        caption = (
            f"Resolution test with synthetic point targets injected into {info['num_maps']} measured test frames "
            f"(super-resolution factor {info['factor']}). $P_\\mathrm{{f}}$: single targets whose peak is a local "
            "maximum in the $3 \\times 3$ bins around the target. $w_r$, $w_v$: median 3\\,dB main-lobe width of a "
            "single target in range and velocity. RMSE$_r$, RMSE$_v$: range and velocity error of its peak, over the "
            "found targets. $s_{50,r}$, $s_{50,v}$: separation of two targets of equal amplitude at which the "
            f"probability of resolution reaches 50\\,\\% (dip of at least {info['dip_db']:g}\\,dB between two maxima "
            f"at the targets).{rise} Resolution of the low-res. frame: "
            f"{100 * info['range_resolution_low_res_m']:.1f}\\,cm "
            f"and {info['velocity_resolution_low_res_mps']:.3f}\\,m/s; bins of the high-res. map: "
            f"{100 * info['range_bin_m']:.2f}\\,cm and {info['velocity_bin_mps']:.3f}\\,m/s. "
            "Values with $\\pm$: mean and standard deviation over several training runs."
        )
        if any("$^{(n=" in line for line in body):
            caption += SEEDS_CAPTION
        path = os.path.join(out_dir, f"{name}.tex")
        write_latex(path, caption, f"tab:{name}", " & ".join(header), body, len(header), "l" + "r" * (len(header) - 1))
        single_header = ["experiment", "run", "method", "snr_db", *sorted(info["single_target"][rows[0][2]][0])]
        write_csv(os.path.join(out_dir, f"{name}_single.csv"), single_header, csv_single)
        curves_header = ["experiment", "method", "axis", "snr_db", "separation_low_res", "separation_m_or_mps"]
        curves_header += ["probability_mean", "probability_std", "n"]
        write_csv(os.path.join(out_dir, f"{name}_curves.csv"), curves_header, csv_curves)


def group_means(root, experiment, group_key, metric_keys):
    """
    Mean of the metrics over the test examples of each group (e.g. environment), averaged over the seeds.
    Returns dict: group -> list of means, or None if there are no results.
    """
    per_seed = []
    for run in experiments.run_ids_of(experiment):
        table = load_per_example(os.path.join(root, run))
        if table is None:
            continue
        groups = {}
        for i, group in enumerate(table[group_key]):
            groups.setdefault(group, []).append(i)
        per_seed.append({g: [float(np.mean(table[key][idx])) for key in metric_keys] for g, idx in groups.items()})
    if not per_seed:
        return None
    return {g: list(np.mean([seed[g] for seed in per_seed], axis=0)) for g in per_seed[0]}


def make_environment_table(root, out_dir):
    """Results for indoor and outdoor environments and for each location."""
    metric_keys = ["rmse_lin", "nmse_db", "lsd", "iou_pfa_1e-3"]
    formats = ["{:.4f}", "{:.2f}", "{:.4f}", "{:.4f}"]
    titles = ["RMSE $\\downarrow$", "NMSE (dB) $\\downarrow$", "LSD $\\downarrow$", "IoU$_{10^{-3}}$ $\\uparrow$"]
    environments = ["indoor", "outdoor"]

    body, csv_rows, location_rows = [], [], []
    for label, experiment in experiments.ENVIRONMENT_TABLE:
        means = group_means(root, experiment, "environment", metric_keys)
        if means is None:
            continue
        cells = [
            f.format(v) for env in environments for f, v in zip(formats, means.get(env, [math.nan] * len(formats)))
        ]
        body.append(" & ".join([label, *cells]) + " \\\\")
        csv_rows.extend([experiment, env, *means[env]] for env in means)
        locations = group_means(root, experiment, "location", metric_keys)
        location_rows.extend([experiment, location, *values] for location, values in locations.items())

    if not body:
        return
    header = (
        " & \\multicolumn{4}{c}{Indoor} & \\multicolumn{4}{c}{Outdoor} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
        "Method & " + " & ".join(titles * 2)
    )
    write_latex(
        os.path.join(out_dir, "environment.tex"),
        "Results for the indoor and outdoor environments of the test set.",
        "tab:environment",
        header,
        body,
        9,
        "lrrrrrrrr",
    )
    write_csv(os.path.join(out_dir, "environment.csv"), ["experiment", "environment", *metric_keys], csv_rows)
    write_csv(os.path.join(out_dir, "locations.csv"), ["experiment", "location", *metric_keys], location_rows)


def make_seed_table(root, out_dir):
    """Results of the individual seeds of all experiments with several seeds."""
    keys = ["rmse_lin", "nmse_db", "lsd", "wlsd", "iou_pfa_1e-2", "iou_pfa_1e-3"]
    rows = []
    for experiment in experiments._BINDS:
        if len(experiments.seeds_of(experiment)) < 2:
            continue
        for run in load_experiment(root, experiment):
            rows.append([experiment, run["run"], *[run["metrics"].get(key) for key in keys]])
    write_csv(os.path.join(out_dir, "seeds.csv"), ["experiment", "run", *keys], rows)


def _factor(experiment):
    """super-resolution factor of an experiment (sampling_rate of its bindings, else 2 as in config.gin)"""
    for bind in experiments._BINDS[experiment]:
        key, _, value = bind.partition("=")
        if key.strip() == "sampling_rate":
            return int(value)
    return 2


def make_comparison_table(root, out_dir, num_resamples=2000, block=50):
    """
    Paired comparison of the first seed of each experiment with the first seed of the reference of the same
    super-resolution factor (R0, for factor 4 r0_x4) on the test examples: for each metric the mean difference
    (experiment - reference), its 95 % confidence interval and the standard deviation over the seeds of the
    reference (the run-to-run variation, only some experiments have several seeds).

    The interval is a paired bootstrap over blocks of `block` consecutive test examples (at most a tenth of the
    test set), because consecutive recordings of a location are similar. The same resamples are used for all
    experiments and metrics. It covers the uncertainty due to the finite test set, not the run-to-run variation:
    a difference is only meaningful if it also exceeds the standard deviation over the seeds.
    """
    keys = ["rmse_lin", "nmse_db", "lsd", "wlsd", "iou_pfa_1e-3"]
    references = {}
    for factor, name in ((2, REFERENCE), (4, REFERENCE_X4)):
        table = load_per_example(os.path.join(root, experiments.run_ids_of(name)[0]))
        if table is None:
            continue
        seed_values = [run["metrics"] for run in load_experiment(root, name)]
        seed_std = {
            key: float(np.std([m[key] for m in seed_values], ddof=1)) if len(seed_values) > 1 else None for key in keys
        }
        references[factor] = (name, table, seed_std)
    if not references:
        return

    rng = np.random.default_rng(0)
    resamples = {}  # number of test examples -> indices (num_resamples, number of test examples)
    for _, table, _ in references.values():
        num = len(table["index"])
        if num not in resamples:
            size = max(1, min(block, num // 10))  # block size
            starts = rng.integers(0, num - size + 1, size=(num_resamples, -(-num // size)))
            resamples[num] = (starts[:, :, np.newaxis] + np.arange(size)).reshape(num_resamples, -1)[:, :num]
    rows = []
    for experiment in experiments._BINDS:
        if experiment in (REFERENCE, REFERENCE_X4) or _factor(experiment) not in references:
            continue
        reference_name, reference, seed_std = references[_factor(experiment)]
        table = load_per_example(os.path.join(root, experiments.run_ids_of(experiment)[0]))
        if table is None or not np.array_equal(table["index"], reference["index"]):
            continue
        row = [experiment, reference_name]
        for key in keys:
            difference = table[key] - reference[key]
            low, high = np.percentile(difference[resamples[len(difference)]].mean(axis=1), [2.5, 97.5])
            row.extend([float(difference.mean()), float(low), float(high), int(low > 0 or high < 0), seed_std[key]])
        rows.append(row)

    suffixes = ["diff", "ci_low", "ci_high", "ci_excludes_zero", "seed_std_reference"]
    header = ["experiment", "reference", *[f"{key}_{suffix}" for key in keys for suffix in suffixes]]
    write_csv(os.path.join(out_dir, "comparison_to_r0.csv"), header, rows)


def make_training_table(root, out_dir):
    """Summary of the training of all runs."""
    keys = ["epochs", "best_epoch", "val_best", "val_last", "val_increase_pct", "train_eval_last", "gap_last"]
    rows = []
    for run in experiments.RUNS:
        run_dir = os.path.join(root, run)
        summary = History(run_dir).summary() if os.path.isdir(run_dir) else None
        if summary is None:
            continue
        state = read_train_state(run_dir) or {}
        rows.append([run, int(state.get("finished", False)), *[summary[key] for key in keys]])
    write_csv(os.path.join(out_dir, "training.csv"), ["run", "finished", *keys], rows)


def make_preview(out_dir):
    """Compile all .tex tables into <out_dir>/tables.pdf to look at them. Skipped without pdflatex."""
    if shutil.which("pdflatex") is None:
        print("pdflatex not found, tables.pdf is not created.")
        return
    names = sorted(f for f in os.listdir(out_dir) if f.endswith(".tex"))
    if not names:
        return
    body = "\n".join(f"\\input{{{os.path.abspath(os.path.join(out_dir, name))}}}\n\\clearpage" for name in names)
    document = (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[a4paper,landscape,margin=1.2cm]{geometry}\n"
        "\\usepackage{booktabs,amsmath,amssymb}\n"
        "\\usepackage{caption}\n"
        "\\usepackage{adjustbox}\n"
        "\\renewcommand{\\tabcolsep}{3pt}\n"
        "\\let\\oldtabular\\tabular\n"
        "\\let\\endoldtabular\\endtabular\n"
        "\\renewenvironment{tabular}[1]{\\begin{adjustbox}{max width=\\textwidth}\\oldtabular{#1}}"
        "{\\endoldtabular\\end{adjustbox}}\n"
        "\\pagestyle{empty}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "tables.tex"), "w", encoding="utf-8") as f:
            f.write(document)
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tables.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("pdflatex failed, tables.pdf is not created:\n" + result.stdout[-1500:])
            return
        shutil.copyfile(os.path.join(tmp, "tables.pdf"), os.path.join(out_dir, "tables.pdf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use the dummy runs")
    parser.add_argument("--epochs", type=int, help="use the runs of scripts/run.sh --epochs N")
    parser.add_argument(
        "--pfa", type=float, default=1e-4, help="design false-alarm rate of the detection columns (default: 1e-4)"
    )
    args = parser.parse_args()

    root = project.output_root(args.dummy, args.epochs)
    out_dir = os.path.join(project.paper_dir(args.dummy, args.epochs), "tables")
    os.makedirs(out_dir, exist_ok=True)
    pfa = f"{args.pfa:.0e}"

    for name, spec in experiments.TABLES.items():
        make_table(name, spec, root, out_dir, pfa)
    make_detection_table(root, out_dir)
    make_resolution_tables(root, out_dir)
    make_environment_table(root, out_dir)
    make_seed_table(root, out_dir)
    make_comparison_table(root, out_dir)
    make_training_table(root, out_dir)
    make_preview(out_dir)
    print(f"Tables written to {out_dir}")


if __name__ == "__main__":
    main()
