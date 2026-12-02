"""Command-line interface: demo, download, preprocess, evaluate, and run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from imu_exercise_reps import __version__
from imu_exercise_reps.data import (
    default_data_dir,
    default_processed_dir,
    download_dataset,
    preprocess_dataset,
)


def _add_data_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for extracted MM-Fit watch files (default: ./data/raw, or $IMU_EXERCISE_REPS_DATA).",
    )


def _add_processed(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory for resampled workouts (default: ./data/processed, or $IMU_EXERCISE_REPS_PROCESSED).",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="imu-exercise-reps",
        description=(
            "Strength-training repetition counting and set segmentation from a "
            "dual-watch IMU, evaluated on the public MM-Fit dataset."
        ),
    )
    parser.add_argument("--version", action="version", version=f"imu-exercise-reps {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download watch IMU + labels from the official MM-Fit zip.")
    _add_data_dir(p_dl)
    p_dl.add_argument("--force", action="store_true", help="Re-download even if files already exist.")

    p_pr = sub.add_parser("preprocess", help="Resample workouts to 50 Hz and cache processed arrays.")
    _add_data_dir(p_pr)
    _add_processed(p_pr)
    p_pr.add_argument("--force", action="store_true", help="Re-write processed files even if they exist.")

    p_ev = sub.add_parser("evaluate", help="Train the TCN if needed and write tables and figures.")
    _add_processed(p_ev)
    p_ev.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV / Markdown tables.")
    p_ev.add_argument("--figure-dir", type=Path, default=Path("figures"), help="Directory for PNG figures.")
    p_ev.add_argument("--epochs", type=int, default=18, help="Maximum TCN training epochs (default: 18).")
    p_ev.add_argument("--baseline-only", action="store_true", help="Skip TCN training; evaluate only the classical methods.")
    p_ev.add_argument("--checkpoint", type=Path, default=None, help="Optional path for the trained TCN checkpoint.")

    p_run = sub.add_parser("run", help="Download if needed, preprocess, then evaluate.")
    _add_data_dir(p_run)
    _add_processed(p_run)
    p_run.add_argument("--output-dir", type=Path, default=Path("results"))
    p_run.add_argument("--figure-dir", type=Path, default=Path("figures"))
    p_run.add_argument("--epochs", type=int, default=18)
    p_run.add_argument("--force-download", action="store_true")
    p_run.add_argument("--baseline-only", action="store_true")

    p_demo = sub.add_parser("demo", help="Run the baseline (and a tiny TCN) on a synthetic workout; no download.")
    p_demo.add_argument("--figure-dir", type=Path, default=Path("figures"))

    args = parser.parse_args(argv)

    if args.command == "download":
        data_dir = args.data_dir if args.data_dir is not None else default_data_dir()
        path = download_dataset(data_dir, force=args.force)
        print(f"Dataset ready at {path}")
        return 0

    if args.command == "preprocess":
        data_dir = args.data_dir if args.data_dir is not None else default_data_dir()
        processed_dir = args.processed_dir if args.processed_dir is not None else default_processed_dir()
        paths = preprocess_dataset(data_dir, processed_dir, force=args.force)
        print(f"Processed {len(paths)} workouts into {processed_dir}")
        return 0

    if args.command in {"evaluate", "run"}:
        data_dir = getattr(args, "data_dir", None)
        data_dir = data_dir if data_dir is not None else default_data_dir()
        processed_dir = args.processed_dir if args.processed_dir is not None else default_processed_dir()
        if args.command == "run":
            download_dataset(data_dir, force=args.force_download)
            preprocess_dataset(data_dir, processed_dir)
        from imu_exercise_reps.evaluate import run_evaluation

        run_evaluation(
            processed_dir,
            args.output_dir,
            args.figure_dir,
            epochs=args.epochs,
            skip_train=args.baseline_only,
            checkpoint=getattr(args, "checkpoint", None),
        )
        return 0

    if args.command == "demo":
        return _run_demo(args.figure_dir)

    parser.print_help()
    return 1


def _run_demo(figure_dir: Path) -> int:
    from imu_exercise_reps.baseline import count_in_intervals, segment_sets
    from imu_exercise_reps.metrics import interval_f1, set_count_scores
    from imu_exercise_reps.plots import plot_example_workout
    from imu_exercise_reps.synthetic import make_synthetic_workout, make_train_val_workouts
    from imu_exercise_reps.train import predict_workout, train_model

    workout = make_synthetic_workout()
    truth = [(s.start_s, s.end_s) for s in workout.sets]
    seg = segment_sets(workout.imu, fs=workout.fs, t0=float(workout.time[0]))
    reps = count_in_intervals(
        workout.imu,
        workout.fs,
        truth,
        exercises=[s.exercise for s in workout.sets],
        t0=float(workout.time[0]),
    )
    pred_counts = [int(r.times.size) for r in reps]
    true_counts = [s.n_reps for s in workout.sets]
    counts = set_count_scores(pred_counts, true_counts)
    sets = interval_f1(seg.intervals, truth)
    print(
        f"Synthetic workout: {len(workout.sets)} sets, {sum(true_counts)} true reps. "
        f"Oracle peak-count MAE={counts.mae:.2f}, exact={100 * counts.exact:.0f}%. "
        f"Energy set F1={sets.f1:.2f}."
    )
    train, val = make_train_val_workouts()
    print("Training a tiny TCN on synthetic workouts (few epochs)")
    result = train_model(train, val, epochs=4, batch_size=8)
    set_p, rep_p = predict_workout(result.model, workout, result.mean, result.std)
    from imu_exercise_reps.baseline import mask_to_intervals, merge_short_gaps

    tcn_intervals = merge_short_gaps(
        mask_to_intervals(set_p >= result.set_threshold, workout.fs, t0=float(workout.time[0]))
    )
    plot_example_workout(
        workout,
        baseline_intervals=seg.intervals,
        tcn_set_prob=set_p,
        tcn_rep_prob=rep_p,
        tcn_intervals=tcn_intervals,
        path=Path(figure_dir) / "demo_synthetic.png",
        start_s=0.0,
        duration_s=float(workout.time[-1]),
    )
    print(f"Wrote {Path(figure_dir) / 'demo_synthetic.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
