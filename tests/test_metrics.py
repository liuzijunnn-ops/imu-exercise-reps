"""Tests for interval matching and count scores."""

from __future__ import annotations

from imu_exercise_reps.metrics import end_to_end_set_counts, interval_f1, interval_iou, set_count_scores


def test_interval_iou_and_f1() -> None:
    truth = [(0.0, 10.0), (20.0, 30.0)]
    pred = [(0.5, 9.5), (40.0, 45.0)]
    scores = interval_f1(pred, truth, iou_threshold=0.5)
    assert scores.tp == 1
    assert scores.fp == 1
    assert scores.fn == 1
    assert 0.4 < scores.f1 < 0.7
    assert interval_iou((0.0, 10.0), (0.0, 10.0)) == 1.0
    assert interval_iou((0.0, 10.0), (10.0, 20.0)) == 0.0


def test_set_count_scores() -> None:
    scores = set_count_scores([10, 9, 12], [10, 10, 10])
    assert scores.n_sets == 3
    assert abs(scores.mae - 1.0) < 1e-9
    assert abs(scores.exact - 1 / 3) < 1e-9
    assert abs(scores.within_1 - 2 / 3) < 1e-9
    assert scores.within_2 == 1.0


def test_end_to_end_penalises_missed_sets() -> None:
    pred_i = [(0.0, 10.0)]
    pred_c = [10]
    true_i = [(0.0, 10.0), (20.0, 30.0)]
    true_c = [10, 10]
    pred, truth, seg = end_to_end_set_counts(pred_i, pred_c, true_i, true_c)
    scores = set_count_scores(pred, truth)
    assert seg.tp == 1 and seg.fn == 1
    assert scores.mae == 5.0  # |10-10| and |0-10|, mean 5
