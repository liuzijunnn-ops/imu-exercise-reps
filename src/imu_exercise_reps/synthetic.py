"""Synthetic dual-watch workouts for tests and the no-data demo."""

from __future__ import annotations

import numpy as np

from imu_exercise_reps.constants import FS, N_CHANNELS, SEED
from imu_exercise_reps.data import SetAnnotation, Workout


def make_synthetic_workout(
    *,
    duration_s: float = 90.0,
    fs: float = FS,
    n_sets: int = 3,
    reps_per_set: int = 8,
    period_s: float = 1.6,
    seed: int = SEED,
    workout_id: str = "synth",
    split: str = "demo",
    exercise: str = "squats",
) -> Workout:
    """A 12-channel recording with rest, then periodic exercise pulses, then rest, repeated."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    imu = rng.normal(0.0, 0.15, size=(n, N_CHANNELS))
    # Gravity-like offset on accelerometer z axes.
    imu[:, 2] += 9.8
    imu[:, 8] += 9.8

    # Lay out sets evenly, leaving rest at both ends.
    usable = duration_s * 0.80
    set_len = reps_per_set * period_s
    if n_sets * set_len > usable:
        set_len = usable / n_sets
        period_s = set_len / reps_per_set
    rest_total = duration_s - n_sets * set_len
    gap = rest_total / (n_sets + 1)
    sets: list[SetAnnotation] = []
    cursor = gap
    for i in range(n_sets):
        start = cursor
        end = start + set_len
        sets.append(SetAnnotation(start_s=start, end_s=end, n_reps=reps_per_set, exercise=exercise))
        # Periodic burst on several channels (both watches, acc + gyro).
        mask = (t >= start) & (t < end)
        phase = 2 * np.pi * (t[mask] - start) / period_s
        pulse = np.sin(phase)
        imu[mask, 0] += 4.0 * pulse
        imu[mask, 3] += 2.5 * np.cos(phase)
        imu[mask, 6] += 3.5 * pulse
        imu[mask, 9] += 2.0 * np.cos(phase)
        cursor = end + gap

    return Workout(
        workout_id=workout_id,
        split=split,
        fs=fs,
        time=t,
        imu=imu,
        channel_ok=np.ones(N_CHANNELS, dtype=bool),
        sets=sets,
    )


def make_train_val_workouts(n_train: int = 3, n_val: int = 1, **kwargs) -> tuple[list[Workout], list[Workout]]:
    train = []
    for i in range(n_train):
        train.append(
            make_synthetic_workout(
                workout_id=f"train{i}",
                split="train",
                seed=SEED + i,
                period_s=1.4 + 0.15 * i,
                **kwargs,
            )
        )
    val = []
    for i in range(n_val):
        val.append(
            make_synthetic_workout(
                workout_id=f"val{i}",
                split="val",
                seed=SEED + 50 + i,
                period_s=1.55,
                **kwargs,
            )
        )
    return train, val
