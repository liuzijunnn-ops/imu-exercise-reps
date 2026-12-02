"""Classical set segmentation and RecoFit-style repetition counting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imu_exercise_reps.constants import (
    DEFAULT_MAX_REP_S,
    DEFAULT_MIN_REP_S,
    FS,
    MAX_REP_S,
    MIN_REP_S,
    SAVGOL_POLY,
    SAVGOL_WINDOW_S,
    SEG_HOP_S,
    SEG_MERGE_GAP_S,
    SEG_MIN_SET_S,
    SEG_WINDOW_S,
)
from imu_exercise_reps.signal_utils import (
    acc_magnitude,
    autocorr_period,
    detect_local_maxima,
    gyro_magnitude,
    nms_peaks,
    pca_1d,
    savgol_smooth,
    standardize,
)


@dataclass
class RepResult:
    times: np.ndarray
    period_s: float
    signal: np.ndarray
    time: np.ndarray


@dataclass
class SegmentResult:
    intervals: list[tuple[float, float]]
    score: np.ndarray
    time: np.ndarray
    threshold: float


def _duration_prior(exercise: str | None) -> tuple[float, float]:
    if exercise is None:
        return DEFAULT_MIN_REP_S, DEFAULT_MAX_REP_S
    return MIN_REP_S.get(exercise, DEFAULT_MIN_REP_S), MAX_REP_S.get(exercise, DEFAULT_MAX_REP_S)


def project_rep_signal(
    imu: np.ndarray,
    fs: float = FS,
    window_s: float = SAVGOL_WINDOW_S,
) -> np.ndarray:
    """Standardise, smooth, and project a (T, C) IMU slice onto its first principal component."""
    imu = np.asarray(imu, dtype=float)
    if imu.ndim == 1:
        imu = imu[:, None]
    x = savgol_smooth(standardize(imu, axis=0), fs=fs, window_s=window_s, poly=SAVGOL_POLY)
    return pca_1d(x)


def count_repetitions(
    imu: np.ndarray,
    fs: float = FS,
    *,
    exercise: str | None = None,
    min_rep_s: float | None = None,
    max_rep_s: float | None = None,
    t0: float = 0.0,
) -> RepResult:
    """Peak + autocorrelation repetition counter in the family of Morris et al. / MM-Fit §4.4.

    The 12-channel (or shorter) slice is assumed to already be a single exercise set.
    Minimum and maximum repetition durations come from the *a priori* exercise table
    unless the caller overrides them. They are not tuned on the evaluation workouts.
    """
    prior_min, prior_max = _duration_prior(exercise)
    min_rep_s = prior_min if min_rep_s is None else float(min_rep_s)
    max_rep_s = prior_max if max_rep_s is None else float(max_rep_s)
    imu = np.asarray(imu, dtype=float)
    # Alternating-arm curls: each watch mainly sees one arm. A joint PCA
    # projection locks onto the two-curl cycle and under-counts by about half.
    # Counting the watches separately and merging peak times is the a priori fix
    # (the MM-Fit protocol uses alternating arms; we do not tune this on test data).
    if (
        exercise == "bicep_curls"
        and imu.ndim == 2
        and imu.shape[1] >= 12
        and not getattr(count_repetitions, "_inner", False)
    ):
        count_repetitions._inner = True
        try:
            left = count_repetitions(imu[:, :6], fs=fs, exercise=exercise, min_rep_s=min_rep_s, max_rep_s=max_rep_s, t0=t0)
            right = count_repetitions(imu[:, 6:12], fs=fs, exercise=exercise, min_rep_s=min_rep_s, max_rep_s=max_rep_s, t0=t0)
        finally:
            count_repetitions._inner = False
        times = np.sort(np.concatenate([left.times, right.times]))
        if times.size:
            kept = [float(times[0])]
            for tau in times[1:]:
                if tau - kept[-1] >= 0.5 * min_rep_s:
                    kept.append(float(tau))
            times = np.asarray(kept, dtype=float)
        # Keep the joint projection only for visualisation.
        signal = project_rep_signal(imu, fs=fs)
        time = t0 + np.arange(signal.size) / fs
        period = float(np.nanmedian([left.period_s, right.period_s]))
        return RepResult(times=times, period_s=period, signal=signal, time=time)
    signal = project_rep_signal(imu, fs=fs)
    time = t0 + np.arange(signal.size) / fs
    min_dist = max(int(round(min_rep_s * fs)), 1)
    peak_idx = detect_local_maxima(signal, min_distance=min_dist)
    if peak_idx.size == 0:
        return RepResult(times=np.array([], dtype=float), period_s=float("nan"), signal=signal, time=time)

    # Amplitude-descending pass: drop smaller neighbours within 0.75 of the local period P.
    order = peak_idx[np.argsort(signal[peak_idx])[::-1]]
    kept: list[int] = []
    periods: list[float] = []
    for idx in order:
        lo = max(0, int(idx - int(round(max_rep_s * fs))))
        hi = min(signal.size, int(idx + int(round(max_rep_s * fs)) + 1))
        period, _strength = autocorr_period(signal[lo:hi], fs, min_rep_s, max_rep_s)
        if not np.isfinite(period) or period <= 0:
            period = float(min_rep_s)
        radius = max(int(round(0.75 * period * fs)), 1)
        if any(abs(int(idx) - k) < radius for k in kept):
            continue
        kept.append(int(idx))
        periods.append(period)
    kept_arr = np.array(sorted(kept), dtype=int)
    if kept_arr.size:
        # Drop weak leftover peaks: below half of the 40th percentile of remaining amplitudes.
        amps = signal[kept_arr]
        positive = amps[amps > 0]
        if positive.size:
            thresh = 0.5 * float(np.percentile(positive, 40))
            kept_arr = kept_arr[amps >= thresh]
    period_s = float(np.median(periods)) if periods else float("nan")
    return RepResult(times=t0 + kept_arr / fs, period_s=period_s, signal=signal, time=time)


def _window_periodicity(x: np.ndarray, fs: float, min_s: float, max_s: float) -> float:
    _period, strength = autocorr_period(x, fs, min_s, max_s)
    return float(max(strength, 0.0))


def motion_score(imu: np.ndarray, fs: float = FS, window_s: float = SEG_WINDOW_S) -> np.ndarray:
    """Per-sample exercise-likeness: motion energy combined with local periodicity."""
    acc = acc_magnitude(imu)
    gyr = gyro_magnitude(imu)
    # Gravity-removed energy proxy: high-pass-like deviation of acc magnitude from its local median.
    win = max(int(round(window_s * fs)), 3)
    kernel = np.ones(win) / win
    acc_mean = np.convolve(acc, kernel, mode="same")
    acc_energy = np.sqrt(np.convolve((acc - acc_mean) ** 2, kernel, mode="same"))
    gyr_energy = np.sqrt(np.convolve((gyr - np.convolve(gyr, kernel, mode="same")) ** 2, kernel, mode="same"))
    energy = 0.6 * acc_energy + 0.4 * gyr_energy
    # Periodicity on a downsampled hop grid, then interpolated.
    hop = max(int(round(SEG_HOP_S * fs)), 1)
    proj = project_rep_signal(imu, fs=fs)
    period_s = np.zeros(proj.size, dtype=float)
    half = win // 2
    for i in range(0, proj.size, hop):
        lo = max(0, i - half)
        hi = min(proj.size, i + half)
        period_s[i] = _window_periodicity(proj[lo:hi], fs, DEFAULT_MIN_REP_S, DEFAULT_MAX_REP_S)
    # Fill hops
    idx = np.arange(0, proj.size, hop)
    if idx[-1] != proj.size - 1:
        idx = np.append(idx, proj.size - 1)
        period_s[-1] = period_s[idx[-2]] if period_s[idx[-2]] else _window_periodicity(proj[-win:], fs, DEFAULT_MIN_REP_S, DEFAULT_MAX_REP_S)
    period_full = np.interp(np.arange(proj.size), idx, period_s[idx])
    # Normalise energy by its 90th percentile so a single threshold generalises across people.
    scale = float(np.percentile(energy, 90) + 1e-6)
    energy_n = energy / scale
    return energy_n * (0.35 + 0.65 * np.clip(period_full, 0.0, 1.0))


def mask_to_intervals(mask: np.ndarray, fs: float, t0: float = 0.0) -> list[tuple[float, float]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.diff(padded.astype(int))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [(t0 + s / fs, t0 + e / fs) for s, e in zip(starts, ends, strict=True)]


def merge_short_gaps(
    intervals: list[tuple[float, float]],
    gap_s: float = SEG_MERGE_GAP_S,
    min_s: float = SEG_MIN_SET_S,
) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged if (e - s) >= min_s]


def segment_sets(
    imu: np.ndarray,
    fs: float = FS,
    *,
    t0: float = 0.0,
    threshold: float | None = None,
    merge_gap_s: float = SEG_MERGE_GAP_S,
    min_set_s: float = SEG_MIN_SET_S,
) -> SegmentResult:
    """Energy + periodicity segmentation of exercise sets in a continuous workout."""
    score = motion_score(imu, fs=fs)
    if threshold is None:
        threshold = _default_threshold(score)
    mask = score >= threshold
    intervals = merge_short_gaps(mask_to_intervals(mask, fs, t0=t0), gap_s=merge_gap_s, min_s=min_set_s)
    time = t0 + np.arange(score.size) / fs
    return SegmentResult(intervals=intervals, score=score, time=time, threshold=float(threshold))


def _default_threshold(score: np.ndarray) -> float:
    # A conservative mid-range cut; evaluate.py may replace this with a validation-tuned value.
    p30, p70 = np.percentile(score, [30, 70])
    return float(0.5 * (p30 + p70))


def tune_segment_threshold(
    scores_and_truth: list[tuple[np.ndarray, np.ndarray, float]],
    merge_gap_s: float = SEG_MERGE_GAP_S,
    min_set_s: float = SEG_MIN_SET_S,
) -> float:
    """Pick a global score threshold that maximises interval F1 on the provided workouts.

    Each item is (score, boolean in-set mask, fs).
    """
    from imu_exercise_reps.metrics import interval_f1

    candidates = np.unique(
        np.concatenate(
            [np.quantile(score, np.linspace(0.20, 0.80, 25)) for score, _mask, _fs in scores_and_truth]
        )
    )
    best_t, best_f1 = 0.5, -1.0
    for thresh in candidates:
        f1s = []
        for score, mask, fs in scores_and_truth:
            pred = merge_short_gaps(mask_to_intervals(score >= thresh, fs), gap_s=merge_gap_s, min_s=min_set_s)
            truth = mask_to_intervals(mask, fs)
            f1s.append(interval_f1(pred, truth).f1)
        mean_f1 = float(np.mean(f1s)) if f1s else -1.0
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_t = float(thresh)
    return best_t


def count_in_intervals(
    imu: np.ndarray,
    fs: float,
    intervals: list[tuple[float, float]],
    *,
    exercises: list[str | None] | None = None,
    t0: float = 0.0,
) -> list[RepResult]:
    results = []
    time = t0 + np.arange(imu.shape[0]) / fs
    for i, (start, end) in enumerate(intervals):
        lo = int(np.searchsorted(time, start, "left"))
        hi = int(np.searchsorted(time, end, "right"))
        lo = min(max(lo, 0), imu.shape[0])
        hi = min(max(hi, lo + 1), imu.shape[0])
        exercise = None if not exercises else exercises[i]
        results.append(count_repetitions(imu[lo:hi], fs=fs, exercise=exercise, t0=time[lo] if lo < time.size else start))
    return results
