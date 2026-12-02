"""Strength-training repetition counting and set segmentation from wearable IMU."""

from imu_exercise_reps.baseline import count_repetitions, segment_sets
from imu_exercise_reps.metrics import interval_f1, set_count_scores

__version__ = "0.1.0"

__all__ = [
    "count_repetitions",
    "interval_f1",
    "segment_sets",
    "set_count_scores",
    "__version__",
]
