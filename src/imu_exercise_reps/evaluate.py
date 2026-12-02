"""Run official-split evaluation, write tables, and generate figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from imu_exercise_reps.baseline import (
    count_in_intervals,
    count_repetitions,
    mask_to_intervals,
    merge_short_gaps,
    motion_score,
    segment_sets,
    tune_segment_threshold,
)
from imu_exercise_reps.constants import (
    CROSS_SUBJECT_WORKOUTS,
    EXERCISE_DISPLAY,
    EXERCISES,
    FS,
    SEED,
    SEG_MERGE_GAP_S,
    SEG_MIN_SET_S,
)
from imu_exercise_reps.data import Workout, default_processed_dir, load_workouts, workouts_for_split
from imu_exercise_reps.metrics import (
    CountScores,
    end_to_end_set_counts,
    frame_f1,
    interval_f1,
    set_count_scores,
)
from imu_exercise_reps.plots import (
    plot_example_workout,
    plot_method_comparison,
    plot_per_exercise,
    plot_set_segmentation,
)
from imu_exercise_reps.signal_utils import detect_local_maxima
from imu_exercise_reps.train import load_checkpoint, predict_workout, save_checkpoint, train_model


def _truth_intervals(workout: Workout) -> list[tuple[float, float]]:
    t0 = float(workout.time[0])
    return [(t0 + s.start_s, t0 + s.end_s) for s in workout.sets]


def _slice_indices(time: np.ndarray, start: float, end: float) -> tuple[int, int]:
    lo = int(np.searchsorted(time, start, "left"))
    hi = int(np.searchsorted(time, end, "right"))
    return lo, max(hi, lo + 1)


def _rep_times_from_prob(prob: np.ndarray, time: np.ndarray, fs: float, start: float, end: float) -> np.ndarray:
    lo, hi = _slice_indices(time, start, end)
    segment = np.asarray(prob[lo:hi], dtype=float)
    if segment.size < 3:
        return np.array([], dtype=float)
    # Adaptive height: half the 40th percentile of positive values, in the spirit of MM-Fit §4.4.
    height = 0.15
    positive = segment[segment > 0]
    if positive.size:
        height = max(0.10, 0.5 * float(np.percentile(positive, 40)))
    min_dist = max(int(round(0.60 * fs)), 1)
    peaks = detect_local_maxima(segment, min_distance=min_dist)
    peaks = peaks[segment[peaks] >= height]
    return time[lo:hi][peaks]


def _count_rows_for_sets(
    workout: Workout,
    method: str,
    protocol: str,
    pred_counts: list[int],
    true_sets: list | None = None,
) -> list[dict]:
    sets = workout.sets if true_sets is None else true_sets
    rows = []
    for s, pred in zip(sets, pred_counts, strict=True):
        rows.append(
            {
                "workout_id": workout.workout_id,
                "split": workout.split,
                "protocol": protocol,
                "method": method,
                "exercise": s.exercise,
                "true_count": int(s.n_reps),
                "pred_count": int(pred),
                "abs_error": abs(int(pred) - int(s.n_reps)),
            }
        )
    return rows


def evaluate_oracle_counts(workout: Workout, method: str, pred_fn) -> list[dict]:
    preds = []
    for s in workout.sets:
        start = float(workout.time[0]) + s.start_s
        end = float(workout.time[0]) + s.end_s
        preds.append(int(pred_fn(workout, start, end, s.exercise)))
    return _count_rows_for_sets(workout, method, "oracle_sets", preds)


def evaluate_segmentation(
    workout: Workout,
    method: str,
    pred_intervals: list[tuple[float, float]],
    pred_counts: list[int],
    set_prob: np.ndarray | None = None,
) -> tuple[dict, list[dict], list[dict]]:
    truth = _truth_intervals(workout)
    true_counts = [s.n_reps for s in workout.sets]
    pred_aligned, true_aligned, seg_scores = end_to_end_set_counts(
        pred_intervals, pred_counts, truth, true_counts
    )
    e2e = set_count_scores(pred_aligned, true_aligned)
    true_mask = workout.in_set_mask()
    if set_prob is not None:
        # Rebuild a mask from intervals so frame F1 is comparable across methods.
        pred_mask = np.zeros(workout.time.size, dtype=bool)
        for start, end in pred_intervals:
            lo, hi = _slice_indices(workout.time, start, end)
            pred_mask[lo:hi] = True
        ff1 = frame_f1(pred_mask, true_mask)
    else:
        pred_mask = np.zeros(workout.time.size, dtype=bool)
        for start, end in pred_intervals:
            lo, hi = _slice_indices(workout.time, start, end)
            pred_mask[lo:hi] = True
        ff1 = frame_f1(pred_mask, true_mask)
    seg_row = {
        "workout_id": workout.workout_id,
        "split": workout.split,
        "method": method,
        "n_true_sets": len(truth),
        "n_pred_sets": len(pred_intervals),
        "precision": seg_scores.precision,
        "recall": seg_scores.recall,
        "f1": seg_scores.f1,
        "mean_iou": seg_scores.mean_iou,
        "frame_f1": ff1,
        "e2e_mae": e2e.mae,
        "e2e_exact": e2e.exact,
        "e2e_within_1": e2e.within_1,
        "e2e_within_2": e2e.within_2,
    }
    # Oracle-style counts using whatever peaks fall inside each *true* set,
    # plus the end-to-end matched counts already summarised above.
    return seg_row, pred_intervals, pred_counts


def _summarise_counts(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rows = []
    for (method, protocol, split), part in frame.groupby(["method", "protocol", "split"], sort=False):
        scores = set_count_scores(part["pred_count"].tolist(), part["true_count"].tolist())
        rows.append(
            {
                "method": method,
                "protocol": protocol,
                "split": split,
                "n_sets": scores.n_sets,
                "mae": scores.mae,
                "exact": scores.exact,
                "within_1": scores.within_1,
                "within_2": scores.within_2,
            }
        )
    return pd.DataFrame(rows)


def _summarise_counts_by_exercise(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rows = []
    for (method, protocol, split, exercise), part in frame.groupby(
        ["method", "protocol", "split", "exercise"], sort=False
    ):
        scores = set_count_scores(part["pred_count"].tolist(), part["true_count"].tolist())
        rows.append(
            {
                "method": method,
                "protocol": protocol,
                "split": split,
                "exercise": exercise,
                "n_sets": scores.n_sets,
                "mae": scores.mae,
                "exact": scores.exact,
                "within_1": scores.within_1,
                "within_2": scores.within_2,
            }
        )
    return pd.DataFrame(rows)


def _summarise_seg(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rows = []
    for (method, split), part in frame.groupby(["method", "split"], sort=False):
        rows.append(
            {
                "method": method,
                "split": split,
                "n_workouts": len(part),
                "precision": part["precision"].mean(),
                "recall": part["recall"].mean(),
                "f1": part["f1"].mean(),
                "mean_iou": part["mean_iou"].mean(),
                "frame_f1": part["frame_f1"].mean(),
                "e2e_mae": part["e2e_mae"].mean(),
                "e2e_exact": part["e2e_exact"].mean(),
                "e2e_within_1": part["e2e_within_1"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _write_summary_md(
    path: Path,
    count_summary: pd.DataFrame,
    exercise_summary: pd.DataFrame,
    seg_summary: pd.DataFrame,
    extra: dict,
) -> None:
    def _row(df: pd.DataFrame, **query) -> pd.Series | None:
        part = df
        for k, v in query.items():
            part = part[part[k] == v]
        if part.empty:
            return None
        return part.iloc[0]

    def fmt_count(row: pd.Series | None) -> str:
        if row is None:
            return "—"
        return (
            f"{row['mae']:.2f} &nbsp; / &nbsp; {100 * row['exact']:.1f}% exact, "
            f"{100 * row['within_1']:.1f}% ±1, {100 * row['within_2']:.1f}% ±2 "
            f"({int(row['n_sets'])} sets)"
        )

    lines = [
        "# imu-exercise-reps evaluation summary",
        "",
        "Official MM-Fit session split of Strömbäck, Huang, and Radu (2020), §5.1.2. "
        "The primary test set is the **cross-subject** split (workouts w00, w05, w12, w13, w20): "
        "participants in those sessions are not present in train or validation. "
        "The seen-subject test is reported only as a reference.",
        "",
        f"The compact TCN was trained with seed {SEED} for {extra.get('epochs_run', '—')} epochs "
        f"(best validation frame-F1 {extra.get('best_val_f1', float('nan')):.3f}; "
        f"set threshold {extra.get('set_threshold', float('nan')):.2f}). "
        f"The classical segmenter threshold was {extra.get('baseline_threshold', float('nan')):.3f}, "
        "chosen on the validation workouts only.",
        "",
        "## Repetition counting given ground-truth set bounds",
        "",
        "Each method is given the annotated start and end of a set and predicts only the repetition count. "
        "This is the protocol used for the signal-processing baseline in the MM-Fit paper.",
        "",
        "| Split | Method | Sets | MAE | Exact | Within 1 | Within 2 |",
        "|-------|--------|-----:|----:|------:|---------:|---------:|",
    ]
    for split in ("cross_subject", "seen_test", "all"):
        for method in ("peak_pca", "tcn"):
            row = _row(count_summary, method=method, protocol="oracle_sets", split=split)
            if row is None:
                continue
            lines.append(
                f"| {split} | {method} | {int(row['n_sets'])} | {row['mae']:.2f} | "
                f"{100 * row['exact']:.1f}% | {100 * row['within_1']:.1f}% | {100 * row['within_2']:.1f}% |"
            )
    lines += [
        "",
        "## End-to-end set segmentation and counting (cross-subject)",
        "",
        "Sets are detected from the continuous dual-watch recording. A predicted set is a true positive "
        "when its intersection-over-union with a unique ground-truth set is at least 0.5. "
        "End-to-end counting matches those sets and treats missed or false sets as count errors. `tcn_peak` uses the TCN set boundaries with the classical peak counter inside each predicted set; it is the recommended pipeline. `tcn` uses the weakly supervised repetition head instead.",
        "",
        "| Method | Set P | Set R | Set F1 | Mean IoU | Frame F1 | E2E MAE | E2E exact | E2E ±1 |",
        "|--------|------:|------:|-------:|---------:|---------:|--------:|----------:|-------:|",
    ]
    for method in ("peak_pca", "tcn", "tcn_peak"):
        row = _row(seg_summary, method=method, split="cross_subject")
        if row is None:
            continue
        lines.append(
            f"| {method} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | "
            f"{row['mean_iou']:.3f} | {row['frame_f1']:.3f} | {row['e2e_mae']:.2f} | "
            f"{100 * row['e2e_exact']:.1f}% | {100 * row['e2e_within_1']:.1f}% |"
        )
    lines += [
        "",
        "## Cross-subject counting by exercise (ground-truth set bounds)",
        "",
        "| Exercise | peak_pca MAE | peak_pca exact | TCN MAE | TCN exact | Sets |",
        "|----------|-------------:|---------------:|--------:|----------:|-----:|",
    ]
    for exercise in EXERCISES:
        base = _row(exercise_summary, method="peak_pca", protocol="oracle_sets", split="cross_subject", exercise=exercise)
        tcn = _row(exercise_summary, method="tcn", protocol="oracle_sets", split="cross_subject", exercise=exercise)
        if base is None and tcn is None:
            continue
        n = int((tcn if tcn is not None else base)["n_sets"])
        b_mae = f"{base['mae']:.2f}" if base is not None else "—"
        b_ex = f"{100 * base['exact']:.1f}%" if base is not None else "—"
        t_mae = f"{tcn['mae']:.2f}" if tcn is not None else "—"
        t_ex = f"{100 * tcn['exact']:.1f}%" if tcn is not None else "—"
        lines.append(f"| {EXERCISE_DISPLAY.get(exercise, exercise)} | {b_mae} | {b_ex} | {t_mae} | {t_ex} | {n} |")
    lines += [
        "",
        "Fold-level tables are in `counts.csv`, `counts_by_exercise.csv`, and `segmentation.csv`.",
        "",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def run_evaluation(
    processed_dir: Path | None = None,
    output_dir: Path = Path("results"),
    figure_dir: Path = Path("figures"),
    *,
    epochs: int = 18,
    skip_train: bool = False,
    checkpoint: Path | None = None,
) -> dict:
    processed_dir = Path(processed_dir) if processed_dir is not None else default_processed_dir()
    output_dir = Path(output_dir)
    figure_dir = Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    workouts = load_workouts(processed_dir)
    train = workouts_for_split(workouts, "train")
    val = workouts_for_split(workouts, "val")
    print("Tuning classical set-segmentation threshold on validation workouts")
    val_pack = [(motion_score(w.imu, fs=w.fs), w.in_set_mask(), w.fs) for w in val]
    baseline_threshold = tune_segment_threshold(val_pack)
    print(f"  baseline threshold = {baseline_threshold:.3f}")

    train_result = None
    ckpt = checkpoint if checkpoint is not None else output_dir / "tcn.pt"
    if not skip_train and Path(ckpt).is_file():
        print(f"Loading trained TCN from {ckpt}")
        train_result = load_checkpoint(ckpt)
        print(
            f"  checkpoint epochs={train_result.epochs_run}, "
            f"val frame-F1={train_result.best_val_f1:.3f}, threshold={train_result.set_threshold:.2f}"
        )
    elif not skip_train:
        print("Training set/rep TCN on official train workouts")
        train_result = train_model(train, val, epochs=epochs)
        save_checkpoint(train_result, ckpt)
        print(
            f"  trained {train_result.epochs_run} epochs, "
            f"val frame-F1={train_result.best_val_f1:.3f}, threshold={train_result.set_threshold:.2f}"
        )

    count_rows: list[dict] = []
    seg_rows: list[dict] = []
    example = None

    for workout in workouts:
        truth = _truth_intervals(workout)
        # --- classical, oracle sets ---
        def _baseline_count(w=workout):
            def fn(ww, start, end, exercise):
                lo, hi = _slice_indices(ww.time, start, end)
                return int(count_repetitions(ww.imu[lo:hi], fs=ww.fs, exercise=exercise, t0=ww.time[lo]).times.size)

            return fn

        count_rows.extend(evaluate_oracle_counts(workout, "peak_pca", _baseline_count()))

        # --- classical, end-to-end ---
        seg = segment_sets(workout.imu, fs=workout.fs, t0=float(workout.time[0]), threshold=baseline_threshold)
        base_reps = count_in_intervals(workout.imu, workout.fs, seg.intervals, t0=float(workout.time[0]))
        base_counts = [int(r.times.size) for r in base_reps]
        seg_row, _, _ = evaluate_segmentation(workout, "peak_pca", seg.intervals, base_counts)
        seg_rows.append(seg_row)

        if train_result is not None:
            set_p, rep_p = predict_workout(train_result.model, workout, train_result.mean, train_result.std)
            # oracle counts from the learned rep head
            def _tcn_count(ww, start, end, exercise, prob=rep_p):
                return int(_rep_times_from_prob(prob, ww.time, ww.fs, start, end).size)

            count_rows.extend(evaluate_oracle_counts(workout, "tcn", _tcn_count))
            pred_intervals = merge_short_gaps(
                mask_to_intervals(set_p >= train_result.set_threshold, workout.fs, t0=float(workout.time[0])),
                gap_s=SEG_MERGE_GAP_S,
                min_s=SEG_MIN_SET_S,
            )
            tcn_counts = [
                int(_rep_times_from_prob(rep_p, workout.time, workout.fs, a, b).size) for a, b in pred_intervals
            ]
            seg_row, _, _ = evaluate_segmentation(workout, "tcn", pred_intervals, tcn_counts, set_prob=set_p)
            seg_rows.append(seg_row)
            # Recommended pipeline: learned set bounds, classical peak counting.
            hybrid_reps = count_in_intervals(
                workout.imu, workout.fs, pred_intervals, t0=float(workout.time[0])
            )
            hybrid_counts = [int(r.times.size) for r in hybrid_reps]
            seg_row, _, _ = evaluate_segmentation(workout, "tcn_peak", pred_intervals, hybrid_counts, set_prob=set_p)
            seg_rows.append(seg_row)
            if workout.workout_id == "w00":
                example = (workout, seg, set_p, rep_p, pred_intervals, tcn_counts)

    counts = pd.DataFrame(count_rows)
    # Add an "all" split copy of oracle counts for the paper-style 616-set view.
    oracle_all = counts[counts["protocol"] == "oracle_sets"].copy()
    oracle_all["split"] = "all"
    counts_with_all = pd.concat([counts, oracle_all], ignore_index=True)
    count_summary = _summarise_counts(counts_with_all)
    exercise_summary = _summarise_counts_by_exercise(counts_with_all)
    seg = pd.DataFrame(seg_rows)
    seg_summary = _summarise_seg(seg)

    counts.to_csv(output_dir / "counts.csv", index=False)
    count_summary.to_csv(output_dir / "counts_summary.csv", index=False)
    exercise_summary.to_csv(output_dir / "counts_by_exercise.csv", index=False)
    seg.to_csv(output_dir / "segmentation.csv", index=False)
    seg_summary.to_csv(output_dir / "segmentation_summary.csv", index=False)

    extra = {
        "epochs_run": 0 if train_result is None else train_result.epochs_run,
        "best_val_f1": float("nan") if train_result is None else train_result.best_val_f1,
        "set_threshold": float("nan") if train_result is None else train_result.set_threshold,
        "baseline_threshold": baseline_threshold,
    }
    _write_summary_md(output_dir / "summary.md", count_summary, exercise_summary, seg_summary, extra)

    plot_method_comparison(count_summary, seg_summary, figure_dir / "method_comparison.png")
    plot_per_exercise(exercise_summary, figure_dir / "per_exercise_mae.png")
    plot_set_segmentation(seg_summary, figure_dir / "set_segmentation.png")
    if example is not None:
        workout, base_seg, set_p, rep_p, tcn_intervals, _counts = example
        plot_example_workout(
            workout,
            baseline_intervals=base_seg.intervals,
            tcn_set_prob=set_p,
            tcn_rep_prob=rep_p,
            tcn_intervals=tcn_intervals,
            path=figure_dir / "example_workout.png",
        )
    print(f"Wrote tables to {output_dir} and figures to {figure_dir}")
    return {"counts": count_summary, "segmentation": seg_summary, "extra": extra}


# Silence unused-import lints for constants used by plots / future hooks.
_ = (CROSS_SUBJECT_WORKOUTS, FS)
