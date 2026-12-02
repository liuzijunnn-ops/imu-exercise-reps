"""Forward pass and a short synthetic training loop."""

from __future__ import annotations

import torch

from imu_exercise_reps.model import SetRepTCN, n_parameters
from imu_exercise_reps.synthetic import make_synthetic_workout, make_train_val_workouts
from imu_exercise_reps.train import predict_workout, train_model


def test_model_forward_preserves_length() -> None:
    model = SetRepTCN()
    x = torch.randn(2, 12, 800)
    set_logits, rep_logits = model(x)
    assert set_logits.shape == (2, 800)
    assert rep_logits.shape == (2, 800)
    assert n_parameters(model) < 100_000


def test_train_and_predict_on_synthetic() -> None:
    train, val = make_train_val_workouts(n_train=2, n_val=1, duration_s=60.0, n_sets=2, reps_per_set=6)
    result = train_model(train, val, epochs=2, batch_size=8)
    workout = make_synthetic_workout(duration_s=60.0, n_sets=2, reps_per_set=6, seed=123)
    set_p, rep_p = predict_workout(result.model, workout, result.mean, result.std, device="cpu")
    assert set_p.shape[0] == workout.imu.shape[0]
    assert rep_p.shape[0] == workout.imu.shape[0]
    assert 0.0 <= float(set_p.min()) and float(set_p.max()) <= 1.0
    assert result.epochs_run >= 1
