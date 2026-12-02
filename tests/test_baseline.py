"""Classical detector tests on synthetic periodic sets."""

from __future__ import annotations

import numpy as np

from imu_exercise_reps.baseline import count_in_intervals, count_repetitions, segment_sets
from imu_exercise_reps.metrics import interval_f1, set_count_scores
from imu_exercise_reps.synthetic import make_synthetic_workout


def test_count_repetitions_recovers_known_reps() -> None:
    workout = make_synthetic_workout(n_sets=2, reps_per_set=8, period_s=1.6, duration_s=60.0)
    results = count_in_intervals(
        workout.imu,
        workout.fs,
        [(s.start_s, s.end_s) for s in workout.sets],
        exercises=[s.exercise for s in workout.sets],
        t0=float(workout.time[0]),
    )
    pred = [int(r.times.size) for r in results]
    true = [s.n_reps for s in workout.sets]
    scores = set_count_scores(pred, true)
    assert scores.mae <= 1.0
    assert scores.within_1 >= 0.5
    # The 1-D projection should be oscillatory inside a set.
    assert results[0].signal.std() > 0.5


def test_segment_sets_finds_synthetic_sets() -> None:
    workout = make_synthetic_workout(n_sets=3, reps_per_set=8, period_s=1.5, duration_s=90.0)
    result = segment_sets(workout.imu, fs=workout.fs, t0=float(workout.time[0]))
    truth = [(s.start_s, s.end_s) for s in workout.sets]
    scores = interval_f1(result.intervals, truth, iou_threshold=0.5)
    assert scores.f1 >= 0.5
    assert scores.tp >= 2


def test_count_repetitions_empty_signal() -> None:
    x = np.zeros((20, 12))
    result = count_repetitions(x, fs=50.0)
    assert result.times.size == 0
