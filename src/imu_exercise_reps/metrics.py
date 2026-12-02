"""Set-boundary and repetition-count metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class IntervalScores:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    mean_iou: float


@dataclass
class CountScores:
    n_sets: int
    mae: float
    exact: float
    within_1: float
    within_2: float
    total_true: int
    total_pred: int


def interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    if union <= 0:
        return 0.0
    return inter / union


def match_intervals(
    predicted: list[tuple[float, float]],
    truth: list[tuple[float, float]],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by IoU, highest first."""
    if not predicted or not truth:
        return []
    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(predicted):
        for j, t in enumerate(truth):
            iou = interval_iou(p, t)
            if iou >= iou_threshold:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_t: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matches.append((i, j, iou))
    return matches


def interval_f1(
    predicted: list[tuple[float, float]],
    truth: list[tuple[float, float]],
    iou_threshold: float = 0.5,
) -> IntervalScores:
    matches = match_intervals(predicted, truth, iou_threshold=iou_threshold)
    tp = len(matches)
    fp = len(predicted) - tp
    fn = len(truth) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_iou = float(np.mean([m[2] for m in matches])) if matches else 0.0
    return IntervalScores(
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        mean_iou=mean_iou,
    )


def frame_f1(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    pred = np.asarray(pred_mask, dtype=bool)
    truth = np.asarray(true_mask, dtype=bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def set_count_scores(pred_counts: list[int], true_counts: list[int]) -> CountScores:
    if len(pred_counts) != len(true_counts):
        raise ValueError("pred_counts and true_counts must have the same length")
    if not true_counts:
        return CountScores(n_sets=0, mae=0.0, exact=0.0, within_1=0.0, within_2=0.0, total_true=0, total_pred=0)
    err = np.abs(np.asarray(pred_counts, dtype=float) - np.asarray(true_counts, dtype=float))
    n = err.size
    return CountScores(
        n_sets=int(n),
        mae=float(err.mean()),
        exact=float(np.mean(err == 0)),
        within_1=float(np.mean(err <= 1)),
        within_2=float(np.mean(err <= 2)),
        total_true=int(np.sum(true_counts)),
        total_pred=int(np.sum(pred_counts)),
    )


def end_to_end_set_counts(
    pred_intervals: list[tuple[float, float]],
    pred_counts: list[int],
    true_intervals: list[tuple[float, float]],
    true_counts: list[int],
    iou_threshold: float = 0.5,
) -> tuple[list[int], list[int], IntervalScores]:
    """Align predicted sets to ground truth and return counts for matched plus missed/false sets.

    A missed set contributes its true count (prediction 0). A false set contributes a
    prediction against a true count of 0. This is a stricter end-to-end view than
    counting only inside ground-truth bounds.
    """
    matches = match_intervals(pred_intervals, true_intervals, iou_threshold=iou_threshold)
    matched_p = {i for i, _j, _iou in matches}
    matched_t = {j for _i, j, _iou in matches}
    pred_out: list[int] = []
    true_out: list[int] = []
    for i, j, _iou in matches:
        pred_out.append(pred_counts[i])
        true_out.append(true_counts[j])
    for j, count in enumerate(true_counts):
        if j not in matched_t:
            pred_out.append(0)
            true_out.append(count)
    for i, count in enumerate(pred_counts):
        if i not in matched_p:
            pred_out.append(count)
            true_out.append(0)
    return pred_out, true_out, interval_f1(pred_intervals, true_intervals, iou_threshold=iou_threshold)
