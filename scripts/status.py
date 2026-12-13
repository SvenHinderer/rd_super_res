"""
Show run progress and flag increases in validation LSD.

    python scripts/status.py [--dummy] [--epochs N] [--threshold PCT] [SELECTION ...]

Select groups, experiments or individual runs. The default is all runs.

    state        - (pending), training, trained (awaiting evaluation) or done
                 evaluating marks an active or interrupted evaluation without training history
    epoch        completed / planned epochs
    best         epoch with the lowest validation LSD
    lsd_best     lowest validation LSD
    lsd_last     latest validation LSD
    rise%        percentage increase from lsd_best to lsd_last
    lsd_train    latest LSD on the training subset
    gap          lsd_last - lsd_train
    loss_rise%   percentage increase from minimum to latest validation loss

OVERFIT marks runs where rise% exceeds --threshold (default 2%). LSD allows comparisons
across training objectives. Each run's validation loss selects checkpoint_best for evaluation.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments
from utils import project
from utils.history import History, is_finished, read_train_state


def run_status(run_dir, threshold_pct):
    """Status of a run as dict: column -> value."""
    has_results = project.has_complete_results(run_dir)
    interrupted = os.path.exists(os.path.join(run_dir, project.RESULTS_DIR, project.EVAL_RUNNING_FILE))
    history = History(run_dir) if os.path.isdir(run_dir) else None
    if not history:  # not started, or a model without training
        return {"state": "done" if has_results else "evaluating" if interrupted else "-"}

    summary = history.summary("val_lsd")
    state = read_train_state(run_dir) or {}
    finished = is_finished(run_dir)
    status = {
        "state": "done" if finished and has_results else "trained" if finished else "training",
        "epoch": f"{summary['epochs']}/{state['epochs'] if state else '?'}",
        "best": summary["best_epoch"],
        "lsd_best": summary["val_best"],
        "lsd_last": summary["val_last"],
        "rise%": summary["val_increase_pct"],
        "lsd_train": summary["train_eval_last"],
        "gap": summary["gap_last"],
        "loss_rise%": history.summary("val_loss")["val_increase_pct"],
        "note": [],
    }
    if summary["val_increase_pct"] > threshold_pct:
        status["note"].append("OVERFIT")
    if state.get("accumulation_steps", 1) > 1:
        status["note"].append(f"{state['accumulation_steps']} sub-batches")
    if not math.isfinite(summary["val_last"]):
        status["note"].append("NaN")
    if finished and interrupted:
        status["note"].append("evaluation running or interrupted")
    return status


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}" if math.isfinite(value) else "nan"
    if isinstance(value, list):
        return ", ".join(value)
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("selection", nargs="*", default=["all"], help="groups, experiments or runs (default: all)")
    parser.add_argument("--dummy", action="store_true", help="show the dummy runs")
    parser.add_argument("--epochs", type=int, help="use the runs of scripts/run.sh --epochs N")
    parser.add_argument("--threshold", type=float, default=2.0, help="percentage for the OVERFIT mark (default: 2)")
    args = parser.parse_args()

    root = project.output_root(args.dummy, args.epochs)
    columns = "run state epoch best lsd_best lsd_last rise% lsd_train gap loss_rise% note".split()
    runs, rows = [], []
    for item in args.selection:
        try:
            runs.extend(experiments.select([item]))
        except ValueError:
            if not os.path.isdir(os.path.join(root, item)):
                raise
            runs.append(item)  # a run that is not defined in experiments.py
    for run in runs:
        status = run_status(os.path.join(root, run), args.threshold)
        rows.append([run, *[format_value(status.get(column)) for column in columns[1:]]])

    widths = [max(len(column), *(len(row[i]) for row in rows)) for i, column in enumerate(columns)]
    print(f"Runs in {root}")
    print("  ".join(column.ljust(width) for column, width in zip(columns, widths)))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))

    states = [row[1] for row in rows]
    num_overfit = sum("OVERFIT" in row[-1] for row in rows)
    print(
        f"\n{len(rows)} runs: {states.count('done')} done, {states.count('trained')} trained, "
        f"{states.count('training')} training, {states.count('evaluating')} evaluating, "
        f"{states.count('-')} not started; "
        f"{num_overfit} marked with OVERFIT (threshold {args.threshold} %)"
    )


if __name__ == "__main__":
    main()
