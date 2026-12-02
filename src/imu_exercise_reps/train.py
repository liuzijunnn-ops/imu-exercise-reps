"""Windowing, weak rep targets, and TCN training on official train/val splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from imu_exercise_reps.baseline import count_repetitions, mask_to_intervals, merge_short_gaps
from imu_exercise_reps.constants import (
    FS,
    MODEL_HOP_S,
    MODEL_WINDOW_S,
    N_CHANNELS,
    REP_GAUSS_S,
    SEED,
)
from imu_exercise_reps.data import Workout
from imu_exercise_reps.metrics import frame_f1, interval_f1
from imu_exercise_reps.model import SetRepTCN


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def channel_stats(workouts: list[Workout]) -> tuple[np.ndarray, np.ndarray]:
    acc = np.concatenate([w.imu for w in workouts], axis=0)
    mean = acc.mean(axis=0)
    std = acc.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def normalise(imu: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (imu - mean) / std


def gaussian_targets(length: int, fs: float, times_s: np.ndarray, t0: float, sigma_s: float = REP_GAUSS_S) -> np.ndarray:
    t = t0 + np.arange(length) / fs
    target = np.zeros(length, dtype=np.float32)
    width = max(sigma_s, 1.0 / fs)
    for centre in times_s:
        target += np.exp(-0.5 * ((t - centre) / width) ** 2)
    return np.clip(target, 0.0, 1.0)


def weak_rep_times(workout: Workout) -> np.ndarray:
    """Pseudo-label peak times inside ground-truth sets, used only on training data."""
    times: list[float] = []
    t = workout.time
    t0 = float(t[0])
    for s in workout.sets:
        lo = int(np.searchsorted(t, t0 + s.start_s, "left"))
        hi = int(np.searchsorted(t, t0 + s.end_s, "right"))
        if hi - lo < 8:
            continue
        result = count_repetitions(workout.imu[lo:hi], fs=workout.fs, exercise=s.exercise, t0=t[lo])
        if abs(result.times.size - s.n_reps) <= max(2, 0.3 * s.n_reps) and result.times.size > 0:
            times.extend(result.times.tolist())
        else:
            # Fall back to N evenly spaced pulses inside the set (weak count supervision).
            centres = np.linspace(s.start_s, s.end_s, s.n_reps + 2, dtype=float)[1:-1]
            times.extend((t0 + centres).tolist())
    return np.asarray(times, dtype=float)


def _extract_windows(
    workout: Workout,
    mean: np.ndarray,
    std: np.ndarray,
    rep_times: np.ndarray,
    window_s: float = MODEL_WINDOW_S,
    hop_s: float = MODEL_HOP_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fs = workout.fs
    win = int(round(window_s * fs))
    hop = int(round(hop_s * fs))
    imu = normalise(workout.imu, mean, std)
    set_mask = workout.in_set_mask().astype(np.float32)
    rep_mask = gaussian_targets(imu.shape[0], fs, rep_times, float(workout.time[0]))
    xs, ys, yr = [], [], []
    if imu.shape[0] < win:
        return (
            np.zeros((0, N_CHANNELS, win), dtype=np.float32),
            np.zeros((0, win), dtype=np.float32),
            np.zeros((0, win), dtype=np.float32),
        )
    for start in range(0, imu.shape[0] - win + 1, hop):
        xs.append(imu[start : start + win].T)
        ys.append(set_mask[start : start + win])
        yr.append(rep_mask[start : start + win])
    return np.stack(xs), np.stack(ys), np.stack(yr)


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y_set: np.ndarray, y_rep: np.ndarray) -> None:
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.y_set = torch.from_numpy(np.asarray(y_set, dtype=np.float32))
        self.y_rep = torch.from_numpy(np.asarray(y_rep, dtype=np.float32))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y_set[idx], self.y_rep[idx]


def build_datasets(
    train_workouts: list[Workout],
    val_workouts: list[Workout],
    *,
    window_s: float = MODEL_WINDOW_S,
    hop_s: float = MODEL_HOP_S,
) -> tuple[WindowDataset, WindowDataset, np.ndarray, np.ndarray]:
    mean, std = channel_stats(train_workouts)
    def _pack(workouts: list[Workout], hop: float) -> WindowDataset:
        xs, ys, yr = [], [], []
        for workout in workouts:
            reps = weak_rep_times(workout)
            x, y, r = _extract_windows(workout, mean, std, reps, window_s=window_s, hop_s=hop)
            if x.size:
                xs.append(x)
                ys.append(y)
                yr.append(r)
        return WindowDataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(yr))

    train_ds = _pack(train_workouts, hop_s)
    val_ds = _pack(val_workouts, hop_s)
    return train_ds, val_ds, mean, std


@dataclass
class TrainResult:
    model: SetRepTCN
    mean: np.ndarray
    std: np.ndarray
    best_val_f1: float
    epochs_run: int
    set_threshold: float


def _set_pos_weight(y_set: torch.Tensor) -> torch.Tensor:
    pos = float(y_set.sum())
    neg = float(y_set.numel() - pos)
    if pos <= 0:
        return torch.tensor(1.0)
    return torch.tensor(neg / pos)


def train_model(
    train_workouts: list[Workout],
    val_workouts: list[Workout],
    *,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str | None = None,
    seed: int = SEED,
) -> TrainResult:
    set_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, val_ds, mean, std = build_datasets(train_workouts, val_workouts)
    if len(train_ds) == 0:
        raise RuntimeError("No training windows were extracted.")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    model = SetRepTCN().to(device)
    set_weight = _set_pos_weight(train_ds.y_set).to(device)
    set_crit = nn.BCEWithLogitsLoss(pos_weight=set_weight)
    rep_crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_f1 = -1.0
    stale = 0
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, ys, yr in train_loader:
            xb = xb.to(device)
            ys = ys.to(device)
            yr = yr.to(device)
            opt.zero_grad(set_to_none=True)
            set_logits, rep_logits = model(xb)
            loss = set_crit(set_logits, ys) + 0.5 * rep_crit(rep_logits, yr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += float(loss.item()) * xb.size(0)
        epochs_run = epoch
        val_f1 = _validation_frame_f1(model, val_loader, device)
        print(f"  epoch {epoch:02d}  loss={running / max(len(train_ds), 1):.4f}  val_frame_F1={val_f1:.3f}")
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break
    model.load_state_dict(best_state)
    model.to(device)
    threshold = tune_model_threshold(model, val_workouts, mean, std, device=device)
    return TrainResult(
        model=model.cpu(),
        mean=mean,
        std=std,
        best_val_f1=float(best_f1),
        epochs_run=epochs_run,
        set_threshold=threshold,
    )


@torch.no_grad()
def _validation_frame_f1(model: SetRepTCN, loader: DataLoader, device: str) -> float:
    model.eval()
    f1s = []
    for xb, ys, _yr in loader:
        set_logits, _rep = model(xb.to(device))
        pred = torch.sigmoid(set_logits).cpu().numpy() >= 0.5
        truth = ys.numpy() >= 0.5
        for p, t in zip(pred, truth, strict=True):
            f1s.append(frame_f1(p, t))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def predict_workout(
    model: SetRepTCN,
    workout: Workout,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    device: str | None = None,
    chunk_s: float = 120.0,
    overlap_s: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample set and rep probabilities for a full workout."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    imu = normalise(workout.imu, mean, std).astype(np.float32)
    fs = workout.fs
    n = imu.shape[0]
    chunk = int(round(chunk_s * fs))
    overlap = int(round(overlap_s * fs))
    set_sum = np.zeros(n, dtype=np.float64)
    rep_sum = np.zeros(n, dtype=np.float64)
    weight = np.zeros(n, dtype=np.float64)
    start = 0
    while start < n:
        end = min(n, start + chunk)
        tensor = torch.from_numpy(imu[start:end].T[None, ...]).to(device)
        set_logits, rep_logits = model(tensor)
        set_p = torch.sigmoid(set_logits)[0].cpu().numpy()
        rep_p = torch.sigmoid(rep_logits)[0].cpu().numpy()
        set_sum[start:end] += set_p
        rep_sum[start:end] += rep_p
        weight[start:end] += 1.0
        if end == n:
            break
        start = end - overlap
    weight = np.maximum(weight, 1e-6)
    return (set_sum / weight).astype(np.float32), (rep_sum / weight).astype(np.float32)


def tune_model_threshold(
    model: SetRepTCN,
    val_workouts: list[Workout],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    device: str | None = None,
) -> float:
    from imu_exercise_reps.constants import SEG_MERGE_GAP_S, SEG_MIN_SET_S

    scores = []
    truths = []
    for workout in val_workouts:
        set_p, _rep = predict_workout(model, workout, mean, std, device=device)
        scores.append(set_p)
        truths.append(workout)
    best_t, best_f1 = 0.5, -1.0
    for thresh in np.linspace(0.25, 0.75, 21):
        f1s = []
        for set_p, workout in zip(scores, truths, strict=True):
            pred = merge_short_gaps(mask_to_intervals(set_p >= thresh, workout.fs, t0=float(workout.time[0])))
            truth = [(float(workout.time[0]) + s.start_s, float(workout.time[0]) + s.end_s) for s in workout.sets]
            f1s.append(interval_f1(pred, truth).f1)
        mean_f1 = float(np.mean(f1s)) if f1s else -1.0
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_t = float(thresh)
    return best_t


def save_checkpoint(result: TrainResult, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": result.model.state_dict(),
            "mean": result.mean,
            "std": result.std,
            "set_threshold": result.set_threshold,
            "best_val_f1": result.best_val_f1,
            "epochs_run": result.epochs_run,
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu") -> TrainResult:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = SetRepTCN()
    model.load_state_dict(payload["model"])
    return TrainResult(
        model=model,
        mean=np.asarray(payload["mean"]),
        std=np.asarray(payload["std"]),
        best_val_f1=float(payload["best_val_f1"]),
        epochs_run=int(payload["epochs_run"]),
        set_threshold=float(payload["set_threshold"]),
    )
