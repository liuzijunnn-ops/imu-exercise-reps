"""Label parsing, interval masks, and processed round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from imu_exercise_reps.data import load_labels, load_processed, save_processed
from imu_exercise_reps.synthetic import make_synthetic_workout
from imu_exercise_reps.signal_utils import resample_uniform


def test_load_labels(tmp_path: Path) -> None:
    path = tmp_path / "w00_labels.csv"
    path.write_text("4040,4500,10,squats\n5435,5928,10,pushups\n")
    rows = load_labels(path)
    assert rows == [(4040, 4500, 10, "squats"), (5435, 5928, 10, "pushups")]


def test_in_set_mask_and_roundtrip(tmp_path: Path) -> None:
    workout = make_synthetic_workout(duration_s=30.0, n_sets=2, reps_per_set=5)
    mask = workout.in_set_mask()
    assert mask.dtype == bool
    assert mask.any() and (~mask).any()
    # Fraction in-set should be close to the annotated duty cycle.
    duty = sum(s.end_s - s.start_s for s in workout.sets) / workout.duration_s
    assert abs(mask.mean() - duty) < 0.08
    path = tmp_path / "synth.npz"
    save_processed(workout, path)
    loaded = load_processed(path)
    assert loaded.workout_id == workout.workout_id
    assert len(loaded.sets) == len(workout.sets)
    assert np.allclose(loaded.imu, workout.imu, atol=1e-5)


def test_resample_uniform_preserves_sine() -> None:
    t = np.linspace(0, 2, 200, endpoint=False)
    y = np.sin(2 * np.pi * 3 * t)
    t2, y2 = resample_uniform(t, y, fs=50.0)
    # 3 Hz sine resampled to 50 Hz should keep amplitude.
    assert y2.max() > 0.9
    assert abs(t2[1] - t2[0] - 1 / 50) < 1e-9
