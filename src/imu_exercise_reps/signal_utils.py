"""Resampling, smoothing, PCA projection, and peak helpers."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from imu_exercise_reps.constants import FS, SAVGOL_POLY, SAVGOL_WINDOW_S


def odd_window(n: int) -> int:
    """Return an odd window length of at least 3 and at most n (if n is large enough)."""
    n = int(n)
    if n < 3:
        return 3 if n >= 3 else max(n, 1)
    if n % 2 == 0:
        n -= 1
    return max(n, 3)


def savgol_smooth(x: np.ndarray, fs: float = FS, window_s: float = SAVGOL_WINDOW_S, poly: int = SAVGOL_POLY) -> np.ndarray:
    """Zero-phase Savitzky–Golay smooth along the time axis (axis 0)."""
    x = np.asarray(x, dtype=float)
    win = odd_window(int(round(window_s * fs)))
    n = x.shape[0]
    if n < win:
        win = odd_window(n if n % 2 == 1 else n - 1) if n >= 3 else 0
    if win < 3 or win <= poly:
        return x.copy()
    return savgol_filter(x, window_length=win, polyorder=poly, axis=0, mode="interp")


def resample_uniform(t: np.ndarray, y: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate columns of `y` onto a uniform grid at `fs` Hz."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
        squeeze = True
    else:
        squeeze = False
    order = np.argsort(t)
    t = t[order]
    y = y[order]
    # Drop exact duplicate times (keep last)
    _, uniq = np.unique(t[::-1], return_index=True)
    keep = len(t) - 1 - uniq
    keep = np.sort(keep)
    t = t[keep]
    y = y[keep]
    if t.size < 2:
        raise ValueError("Need at least two unique timestamps to resample.")
    t_out = np.arange(t[0], t[-1] + 0.5 / fs, 1.0 / fs)
    y_out = np.column_stack([np.interp(t_out, t, y[:, j]) for j in range(y.shape[1])])
    if squeeze:
        y_out = y_out[:, 0]
    return t_out, y_out


def standardize(x: np.ndarray, axis: int = 0, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mean = np.mean(x, axis=axis, keepdims=True)
    std = np.std(x, axis=axis, keepdims=True)
    return (x - mean) / (std + eps)


def pca_1d(x: np.ndarray) -> np.ndarray:
    """Project (T, C) onto the first principal component; flip so the larger peaks are positive."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        proj = x - np.mean(x)
    else:
        xc = x - np.mean(x, axis=0, keepdims=True)
        # Economy SVD on the covariance is cheaper when T >> C.
        cov = (xc.T @ xc) / max(len(xc) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        vec = eigvecs[:, int(np.argmax(eigvals))]
        proj = xc @ vec
    # Prefer a polarity where the stronger extrema are peaks.
    if np.max(proj) < -np.min(proj):
        proj = -proj
    return proj


def acc_magnitude(imu: np.ndarray) -> np.ndarray:
    """Acceleration magnitude from a 12-channel dual-watch array, in the stored units."""
    imu = np.asarray(imu, dtype=float)
    left = np.linalg.norm(imu[:, 0:3], axis=1)
    right = np.linalg.norm(imu[:, 6:9], axis=1)
    return 0.5 * (left + right)


def gyro_magnitude(imu: np.ndarray) -> np.ndarray:
    imu = np.asarray(imu, dtype=float)
    left = np.linalg.norm(imu[:, 3:6], axis=1)
    right = np.linalg.norm(imu[:, 9:12], axis=1)
    return 0.5 * (left + right)


def autocorr_period(x: np.ndarray, fs: float, min_s: float, max_s: float) -> tuple[float, float]:
    """Return (period_s, peak_correlation) of a 1-D signal in the lag range [min_s, max_s]."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    if x.size < int(fs * min_s) + 3:
        return float("nan"), 0.0
    var = float(np.dot(x, x))
    if var <= 1e-12:
        return float("nan"), 0.0
    ac = np.correlate(x, x, mode="full")
    mid = x.size - 1
    lo = max(1, int(round(min_s * fs)))
    hi = min(x.size - 1, int(round(max_s * fs)))
    if hi <= lo:
        return float("nan"), 0.0
    segment = ac[mid + lo : mid + hi + 1]
    k = int(np.argmax(segment))
    period = (lo + k) / fs
    strength = float(segment[k] / var)
    return period, strength


def nms_peaks(values: np.ndarray, min_distance: int) -> np.ndarray:
    """Keep local maxima that are the highest within `min_distance` samples, strongest first."""
    if values.size == 0:
        return np.array([], dtype=int)
    order = np.argsort(values)[::-1]
    kept: list[int] = []
    taken = np.zeros(values.size, dtype=bool)
    for idx in order:
        if taken[idx]:
            continue
        kept.append(int(idx))
        lo = max(0, int(idx) - min_distance)
        hi = min(values.size, int(idx) + min_distance + 1)
        taken[lo:hi] = True
    return np.array(sorted(kept), dtype=int)


def detect_local_maxima(x: np.ndarray, min_distance: int = 1) -> np.ndarray:
    """Indices of strict local maxima, then NMS at `min_distance`."""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(x, distance=max(int(min_distance), 1))
    return peaks.astype(int)


def moving_std(x: np.ndarray, win: int) -> np.ndarray:
    """Centered moving standard deviation, padded at the edges."""
    x = np.asarray(x, dtype=float)
    win = max(int(win), 1)
    if win == 1:
        return np.zeros_like(x)
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    half = win // 2
    n = x.size
    out = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        k = hi - lo
        s = c1[hi] - c1[lo]
        q = c2[hi] - c2[lo]
        var = max(q / k - (s / k) ** 2, 0.0)
        out[i] = np.sqrt(var)
    return out
