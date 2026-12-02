"""Dataset constants, official splits, and a priori detector settings."""

from __future__ import annotations

# Official MM-Fit archive hosted by the authors (see https://mmfit.github.io/).
DATASET_URL = "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip"
DATASET_BYTES = 1_742_309_258

VIDEO_FPS = 30.0
# Target rate used throughout the MM-Fit paper for inertial streams.
FS = 50.0

DEVICES = ("sw_l", "sw_r")
MODALITIES = ("acc", "gyr")
CHANNEL_NAMES = (
    "sw_l_acc_x",
    "sw_l_acc_y",
    "sw_l_acc_z",
    "sw_l_gyr_x",
    "sw_l_gyr_y",
    "sw_l_gyr_z",
    "sw_r_acc_x",
    "sw_r_acc_y",
    "sw_r_acc_z",
    "sw_r_gyr_x",
    "sw_r_gyr_y",
    "sw_r_gyr_z",
)
N_CHANNELS = len(CHANNEL_NAMES)

# Needed entries inside mm-fit.zip (watch IMU + set labels only).
NEEDED_SUFFIXES = (
    "_sw_l_acc.npy",
    "_sw_l_gyr.npy",
    "_sw_r_acc.npy",
    "_sw_r_gyr.npy",
    "_labels.csv",
)

WORKOUT_IDS = tuple(f"w{i:02d}" for i in range(21))

# Official session assignment from Strömbäck, Huang, and Radu (2020), §5.1.2.
# The cross-subject test workouts are from participants who never appear in
# train, validation, or the seen-subject test set.
TRAIN_WORKOUTS = ("w01", "w02", "w03", "w04", "w06", "w07", "w08", "w16", "w17", "w18")
VAL_WORKOUTS = ("w14", "w15", "w19")
SEEN_TEST_WORKOUTS = ("w09", "w10", "w11")
CROSS_SUBJECT_WORKOUTS = ("w00", "w05", "w12", "w13", "w20")

SPLIT_OF = {}
for _wid in TRAIN_WORKOUTS:
    SPLIT_OF[_wid] = "train"
for _wid in VAL_WORKOUTS:
    SPLIT_OF[_wid] = "val"
for _wid in SEEN_TEST_WORKOUTS:
    SPLIT_OF[_wid] = "seen_test"
for _wid in CROSS_SUBJECT_WORKOUTS:
    SPLIT_OF[_wid] = "cross_subject"

EXERCISES = (
    "squats",
    "lunges",
    "bicep_curls",
    "situps",
    "pushups",
    "tricep_extensions",
    "dumbbell_rows",
    "jumping_jacks",
    "dumbbell_shoulder_press",
    "lateral_shoulder_raises",
)

# Minimum / maximum plausible repetition duration, fixed a priori from typical
# gym cadences (not tuned on MM-Fit test workouts). Jumping jacks are faster;
# most resistance-training reps sit in the 1–4 s range.
MIN_REP_S = {
    "squats": 1.2,
    "lunges": 1.2,
    "bicep_curls": 0.70,
    "situps": 1.2,
    "pushups": 1.0,
    "tricep_extensions": 1.2,
    "dumbbell_rows": 1.2,
    "jumping_jacks": 0.50,
    "dumbbell_shoulder_press": 1.2,
    "lateral_shoulder_raises": 1.2,
}
MAX_REP_S = {
    "squats": 5.0,
    "lunges": 5.0,
    "bicep_curls": 4.0,
    "situps": 5.0,
    "pushups": 4.5,
    "tricep_extensions": 5.0,
    "dumbbell_rows": 5.0,
    "jumping_jacks": 2.5,
    "dumbbell_shoulder_press": 5.0,
    "lateral_shoulder_raises": 5.0,
}
DEFAULT_MIN_REP_S = 0.60
DEFAULT_MAX_REP_S = 5.0

# Savitzky–Golay smoothing for the RecoFit-style counter, in seconds.
SAVGOL_WINDOW_S = 0.31
SAVGOL_POLY = 3

# Set-segmentation windows (a priori).
SEG_WINDOW_S = 2.0
SEG_HOP_S = 0.25
# Merge predicted gaps shorter than this; drop segments shorter than this.
SEG_MERGE_GAP_S = 2.5
SEG_MIN_SET_S = 4.0

# Learned model
SEED = 42
MODEL_WINDOW_S = 16.0
MODEL_HOP_S = 4.0
REP_GAUSS_S = 0.12

EXERCISE_DISPLAY = {
    "squats": "Squats",
    "lunges": "Lunges",
    "bicep_curls": "Bicep curls",
    "situps": "Sit-ups",
    "pushups": "Push-ups",
    "tricep_extensions": "Triceps extensions",
    "dumbbell_rows": "Dumbbell rows",
    "jumping_jacks": "Jumping jacks",
    "dumbbell_shoulder_press": "Shoulder press",
    "lateral_shoulder_raises": "Lateral raises",
}
