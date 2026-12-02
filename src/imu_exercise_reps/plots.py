"""Publication-style figures for the evaluation report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import os
import matplotlib

# These modules only write PNG files. Use a non-interactive backend unless
# the caller already chose one (e.g. MPLBACKEND=TkAgg).
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

from matplotlib import pyplot as plt

from imu_exercise_reps.constants import EXERCISE_DISPLAY, EXERCISES
from imu_exercise_reps.data import Workout
from imu_exercise_reps.signal_utils import acc_magnitude

METHOD_COLORS = {
    "peak_pca": "#0072B2",
    "tcn": "#CC79A7",
    "tcn_peak": "#E69F00",
}
METHOD_LABELS = {
    "peak_pca": "Peak + PCA",
    "tcn": "TCN (sets + reps)",
    "tcn_peak": "TCN sets + Peak",
}
SPLIT_TITLE = {
    "cross_subject": "Cross-subject test",
    "seen_test": "Seen-subject test",
    "all": "All workouts",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _pick(frame: pd.DataFrame, **query) -> pd.Series | None:
    part = frame
    for key, value in query.items():
        part = part[part[key] == value]
    if part.empty:
        return None
    return part.iloc[0]


def plot_method_comparison(count_summary: pd.DataFrame, seg_summary: pd.DataFrame, path: Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))

    # Panel 1: oracle counting MAE
    oracle_methods = [m for m in ("peak_pca", "tcn") if m in set(count_summary["method"])]
    x = np.arange(len(oracle_methods))
    mae = []
    for m in oracle_methods:
        row = _pick(count_summary, method=m, protocol="oracle_sets", split="cross_subject")
        mae.append(float(row["mae"]) if row is not None else 0.0)
    axes[0].bar(x, mae, color=[METHOD_COLORS[m] for m in oracle_methods])
    axes[0].set_xticks(x, [METHOD_LABELS[m] for m in oracle_methods], rotation=15, ha="right")
    axes[0].set_ylabel("MAE (reps / set)")
    axes[0].set_title("Count error (GT set bounds)")

    # Panel 2: set F1
    set_methods = [m for m in ("peak_pca", "tcn") if m in set(seg_summary["method"])]
    x = np.arange(len(set_methods))
    f1 = []
    for m in set_methods:
        row = _pick(seg_summary, method=m, split="cross_subject")
        f1.append(float(row["f1"]) if row is not None else 0.0)
    axes[1].bar(x, f1, color=[METHOD_COLORS[m] for m in set_methods])
    axes[1].set_xticks(x, [METHOD_LABELS[m] for m in set_methods], rotation=15, ha="right")
    axes[1].set_ylabel("Set F1 (IoU ≥ 0.5)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("End-to-end set segmentation")

    # Panel 3: end-to-end count MAE
    e2e_methods = [m for m in ("peak_pca", "tcn", "tcn_peak") if m in set(seg_summary["method"])]
    x = np.arange(len(e2e_methods))
    e2e = []
    for m in e2e_methods:
        row = _pick(seg_summary, method=m, split="cross_subject")
        e2e.append(float(row["e2e_mae"]) if row is not None else 0.0)
    axes[2].bar(x, e2e, color=[METHOD_COLORS[m] for m in e2e_methods])
    axes[2].set_xticks(x, [METHOD_LABELS[m] for m in e2e_methods], rotation=15, ha="right")
    axes[2].set_ylabel("End-to-end MAE (reps / set)")
    axes[2].set_title("End-to-end counting")

    fig.suptitle("Cross-subject evaluation on MM-Fit (official held-out sessions)", y=1.03)
    fig.tight_layout()
    _save(fig, path)


def plot_per_exercise(exercise_summary: pd.DataFrame, path: Path) -> None:
    _apply_style()
    part = exercise_summary[
        (exercise_summary["protocol"] == "oracle_sets") & (exercise_summary["split"] == "cross_subject")
    ]
    exercises = [e for e in EXERCISES if e in set(part["exercise"])]
    x = np.arange(len(exercises))
    fig, ax = plt.subplots(figsize=(10.8, 4.0))
    vals = []
    for exercise in exercises:
        row = _pick(part, method="peak_pca", exercise=exercise)
        vals.append(float(row["mae"]) if row is not None else 0.0)
    ax.bar(x, vals, color=METHOD_COLORS["peak_pca"])
    ax.set_xticks(x, [EXERCISE_DISPLAY.get(e, e) for e in exercises], rotation=30, ha="right")
    ax.set_ylabel("MAE (reps / set)")
    ax.set_title("Cross-subject Peak+PCA repetition MAE by exercise (ground-truth set bounds)")
    fig.tight_layout()
    _save(fig, path)


def plot_set_segmentation(seg_summary: pd.DataFrame, path: Path) -> None:
    _apply_style()
    methods = [m for m in ("peak_pca", "tcn") if m in set(seg_summary["method"])]
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("frame_f1", "Frame F1")]
    x = np.arange(len(metrics))
    width = 0.38 if len(methods) > 1 else 0.6
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, method in enumerate(methods):
        row = _pick(seg_summary, method=method, split="cross_subject")
        vals = [float(row[k]) if row is not None else 0.0 for k, _ in metrics]
        offset = (i - (len(methods) - 1) / 2) * width
        label = "Peak + PCA" if method == "peak_pca" else "TCN"
        ax.bar(x + offset, vals, width=width, color=METHOD_COLORS[method], label=label)
    ax.set_xticks(x, [lab for _k, lab in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-subject set segmentation")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_example_workout(
    workout: Workout,
    *,
    baseline_intervals: list[tuple[float, float]],
    tcn_set_prob: np.ndarray,
    tcn_rep_prob: np.ndarray,
    tcn_intervals: list[tuple[float, float]],
    path: Path,
    start_s: float | None = None,
    duration_s: float = 180.0,
) -> None:
    """Plot a few minutes of a workout: IMU energy, predicted sets, and rep pulses."""
    _apply_style()
    t = workout.time - float(workout.time[0])
    if start_s is None:
        # Centre the window on the third annotated set if possible, otherwise the first.
        idx = min(2, len(workout.sets) - 1) if workout.sets else 0
        start_s = max(0.0, workout.sets[idx].start_s - 20.0) if workout.sets else 0.0
    end_s = start_s + duration_s
    lo = int(np.searchsorted(t, start_s, "left"))
    hi = int(np.searchsorted(t, end_s, "right"))
    tt = t[lo:hi]
    energy = acc_magnitude(workout.imu)[lo:hi]
    # Demean for display.
    energy = energy - np.median(energy)

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0, 1.0]})

    axes[0].plot(tt, energy, color="#4C4C4C", lw=0.7, label="Acc. magnitude (centred)")
    for i, s in enumerate(workout.sets):
        if s.end_s < start_s or s.start_s > end_s:
            continue
        axes[0].axvspan(s.start_s, s.end_s, color="#0072B2", alpha=0.15, zorder=0)
        mid = 0.5 * (s.start_s + s.end_s)
        if start_s <= mid <= end_s:
            axes[0].text(
                mid,
                axes[0].get_ylim()[1] if False else np.percentile(energy, 97),
                EXERCISE_DISPLAY.get(s.exercise, s.exercise),
                ha="center",
                va="bottom",
                fontsize=7,
                color="#003366",
            )
    axes[0].set_ylabel("Watch acc. (a.u.)")
    axes[0].set_title(f"{workout.workout_id}: ground-truth sets (blue) and IMU")

    axes[1].plot(tt, tcn_set_prob[lo:hi], color=METHOD_COLORS["tcn"], lw=1.0, label="TCN set probability")
    for a, b in tcn_intervals:
        if b < start_s or a > end_s:
            continue
        axes[1].axvspan(a - float(workout.time[0]), b - float(workout.time[0]), color=METHOD_COLORS["tcn"], alpha=0.18)
    for a, b in baseline_intervals:
        if b < start_s or a > end_s:
            continue
        axes[1].axvspan(
            a - float(workout.time[0]),
            b - float(workout.time[0]),
            color=METHOD_COLORS["peak_pca"],
            alpha=0.12,
        )
    axes[1].set_ylabel("P(in set)")
    axes[1].set_ylim(-0.05, 1.15)
    axes[1].set_title("Predicted sets (orange = TCN, light blue = peak/energy baseline)")

    axes[2].plot(tt, tcn_rep_prob[lo:hi], color="#D55E00", lw=0.9, label="TCN rep probability")
    axes[2].set_ylabel("P(rep)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylim(-0.05, 1.15)
    axes[2].set_title("Learned repetition pulses")
    axes[2].set_xlim(start_s, end_s)

    fig.tight_layout()
    _save(fig, path)
