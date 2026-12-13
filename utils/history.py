"""
Training history of a run (history.csv, one row per epoch) and the state of its training (train_state.json).
Without TensorFlow, so that the analysis scripts can use it.
"""

import csv
import json
import math
import os

HISTORY_FILE = "history.csv"
TRAIN_STATE_FILE = "train_state.json"


def _parse(value):
    """A CSV value as int, float (NaN if empty) or str."""
    if value == "":
        return math.nan
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number


class History:
    """The rows of <run_dir>/history.csv as dicts."""

    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, HISTORY_FILE)
        self.rows = []
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8", newline="") as f:
                self.rows = [{key: _parse(value) for key, value in row.items()} for row in csv.DictReader(f)]

    def __len__(self):
        return len(self.rows)

    def column(self, key):
        """Values of one column as list, NaN where the value is missing."""
        return [row.get(key, math.nan) for row in self.rows]

    def has_epoch(self, epoch):
        return any(row["epoch"] == epoch for row in self.rows)

    def truncate(self, num_epochs):
        """Remove the rows of all epochs after `num_epochs`."""
        self.rows = [row for row in self.rows if row["epoch"] <= num_epochs]

    def append(self, row):
        """Append a row and rewrite the CSV file. The columns are the keys of all rows, in order of appearance."""
        self.rows.append(row)
        fieldnames = list(dict.fromkeys(key for row in self.rows for key in row))
        with open(self.path, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

    def best(self, key="val_loss"):
        """Returns (epoch, value) of the row with the lowest finite value of `key`, or (None, inf)."""
        candidates = [(row[key], row["epoch"]) for row in self.rows if math.isfinite(row.get(key, math.nan))]
        if not candidates:
            return None, math.inf
        value, epoch = min(candidates)
        return epoch, value

    def summary(self, key="val_loss"):
        """
        Summary of the training to detect overfitting, for the validation loss (key 'val_loss') or a validation
        metric (e.g. 'val_lsd'), compared with the same value on the training subset ('train_eval_...').
        None if the history is empty, else a dict with
            epochs:            number of trained epochs
            best_epoch:        epoch with the lowest value
            val_best:          value of the best epoch
            val_last:          value of the last epoch
            val_increase_pct:  increase from the best to the last epoch in percent
            train_eval_last:   value on the training subset (inference mode) after the last epoch
            gap_last:          val_last - train_eval_last, the generalization gap
        """

        if not self.rows:
            return None
        best_epoch, val_best = self.best(key)
        last = self.rows[-1]
        val_last = last.get(key, math.nan)
        train_eval_last = last.get("train_eval_" + key[len("val_") :], math.nan)
        return {
            "epochs": last["epoch"],
            "best_epoch": best_epoch,
            "val_best": val_best,
            "val_last": val_last,
            "val_increase_pct": 100.0 * (val_last - val_best) / abs(val_best) if best_epoch else math.nan,
            "train_eval_last": train_eval_last,
            "gap_last": val_last - train_eval_last,
        }


def is_finished(run_dir):
    """Whether the training of the run is finished (all epochs)."""
    state = read_train_state(run_dir)
    return state is not None and bool(state.get("finished", False))


def read_train_state(run_dir):
    """State of the training of a run, or None if the run was not started."""
    path = os.path.join(run_dir, TRAIN_STATE_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_train_state(run_dir, state):
    with open(os.path.join(run_dir, TRAIN_STATE_FILE), mode="w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)
