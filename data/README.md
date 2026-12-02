# Data

This directory is a placeholder. The MM-Fit recordings are **not** redistributed with the repository.

```bash
imu-exercise-reps download     # official mm-fit.zip, watch IMU + labels only, into data/raw/
imu-exercise-reps preprocess   # resampled 50 Hz dual-watch arrays into data/processed/
```

You can override the locations with `$IMU_EXERCISE_REPS_DATA` and `$IMU_EXERCISE_REPS_PROCESSED`.

See the root README for licence terms, citation, and why only the two wrist-watch accelerometer and gyroscope streams (plus the label CSVs) are downloaded from the 1.7 GB archive.
