"""Download, parse, and resample the MM-Fit dual-watch IMU streams."""

from __future__ import annotations

import csv
import os
import struct
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from imu_exercise_reps.constants import (
    CROSS_SUBJECT_WORKOUTS,
    DATASET_BYTES,
    DATASET_URL,
    FS,
    NEEDED_SUFFIXES,
    SEEN_TEST_WORKOUTS,
    SPLIT_OF,
    TRAIN_WORKOUTS,
    VAL_WORKOUTS,
    VIDEO_FPS,
    WORKOUT_IDS,
)

@dataclass
class SetAnnotation:
    start_s: float
    end_s: float
    n_reps: int
    exercise: str


@dataclass
class Workout:
    workout_id: str
    split: str
    fs: float
    time: np.ndarray
    imu: np.ndarray
    channel_ok: np.ndarray
    sets: list[SetAnnotation] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        if self.time.size == 0:
            return 0.0
        return float(self.time[-1] - self.time[0])

    def in_set_mask(self) -> np.ndarray:
        mask = np.zeros(self.time.size, dtype=bool)
        t0 = float(self.time[0])
        for s in self.sets:
            lo = int(np.searchsorted(self.time, t0 + s.start_s, "left"))
            hi = int(np.searchsorted(self.time, t0 + s.end_s, "right"))
            mask[lo:hi] = True
        return mask


def default_data_dir() -> Path:
    env = os.environ.get("IMU_EXERCISE_REPS_DATA")
    if env:
        return Path(env)
    return Path("data") / "raw"


def default_processed_dir() -> Path:
    env = os.environ.get("IMU_EXERCISE_REPS_PROCESSED")
    if env:
        return Path(env)
    return Path("data") / "processed"


def _http_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "imu-exercise-reps/0.1.1 (research download)",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            expected = end - start + 1
            if len(data) != expected:
                raise RuntimeError(f"short read: got {len(data)} bytes, expected {expected}")
            return data
        except Exception as exc:  # noqa: BLE001 — retry then raise
            last = exc
            time.sleep(1.5 * (attempt + 1))
    assert last is not None
    raise last


def _list_needed_zip_entries(url: str = DATASET_URL) -> list[dict]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "imu-exercise-reps/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        size = int(resp.headers["Content-Length"])
    tail_len = min(size, 1024 * 1024)
    tail = _http_range(url, size - tail_len, size - 1)
    idx = tail.rfind(b"PK\x05\x06")
    if idx < 0:
        raise RuntimeError("Could not find the ZIP end-of-central-directory record.")
    eocd = tail[idx:]
    cd_size = struct.unpack_from("<I", eocd, 12)[0]
    cd_off = struct.unpack_from("<I", eocd, 16)[0]
    cd = _http_range(url, cd_off, cd_off + cd_size - 1)
    entries: list[dict] = []
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        method, = struct.unpack_from("<H", cd, pos + 10)
        comp_size, uncomp_size = struct.unpack_from("<II", cd, pos + 20)
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", cd, pos + 28)
        local_off, = struct.unpack_from("<I", cd, pos + 42)
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        pos += 46 + name_len + extra_len + comment_len
        if any(name.endswith(suf) for suf in NEEDED_SUFFIXES):
            entries.append(
                {
                    "name": name,
                    "local_off": local_off,
                    "comp": comp_size,
                    "uncomp": uncomp_size,
                    "method": method,
                }
            )
    if not entries:
        raise RuntimeError("No watch-IMU or label files were found in the MM-Fit archive.")
    return entries


def _extract_zip_entry(url: str, entry: dict) -> bytes:
    lo = int(entry["local_off"])
    header = _http_range(url, lo, lo + 30 + 512 - 1)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header for {entry['name']}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    already = header[30 + name_len + extra_len :]
    need = int(entry["comp"])
    if len(already) > need:
        already = already[:need]
    remain = need - len(already)
    if remain > 0:
        rest_start = lo + 30 + name_len + extra_len + len(already)
        already = already + _http_range(url, rest_start, rest_start + remain - 1)
    method = int(entry["method"])
    if method == 0:
        data = already
    elif method == 8:
        data = zlib.decompress(already, -15)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {method} for {entry['name']}")
    if len(data) != int(entry["uncomp"]):
        raise RuntimeError(f"Size mismatch for {entry['name']}: {len(data)} != {entry['uncomp']}")
    return data


def _dest_for_entry(data_dir: Path, name: str) -> Path:
    parts = Path(name).parts
    if parts and parts[0] == "mm-fit":
        parts = parts[1:]
    return data_dir.joinpath(*parts)


def download_dataset(data_dir: Path | None = None, *, force: bool = False, url: str = DATASET_URL) -> Path:
    """Range-read only the dual-watch IMU files and label CSVs from the official zip."""
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Listing needed files in {url} ({DATASET_BYTES / 1e9:.2f} GB archive)")
    entries = _list_needed_zip_entries(url)
    print(f"Downloading {len(entries)} files (watch accelerometer/gyroscope + labels) into {data_dir}")
    for i, entry in enumerate(entries, 1):
        dest = _dest_for_entry(data_dir, entry["name"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size == int(entry["uncomp"]) and not force:
            continue
        payload = _extract_zip_entry(url, entry)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(dest)
        if i % 10 == 0 or i == len(entries):
            print(f"  {i}/{len(entries)} {dest.relative_to(data_dir)}")
    missing = [wid for wid in WORKOUT_IDS if not workout_raw_complete(data_dir, wid)]
    if missing:
        raise RuntimeError(f"Download finished but workouts are incomplete: {missing}")
    return data_dir


def workout_raw_complete(data_dir: Path, workout_id: str) -> bool:
    folder = Path(data_dir) / workout_id
    if not folder.is_dir():
        return False
    for suffix in NEEDED_SUFFIXES:
        if not (folder / f"{workout_id}{suffix}").is_file():
            return False
    return True


def load_labels(path: Path) -> list[tuple[int, int, int, str]]:
    rows: list[tuple[int, int, int, str]] = []
    with Path(path).open("r", newline="") as handle:
        for line in csv.reader(handle):
            if not line or line[0].strip().startswith("#"):
                continue
            rows.append((int(line[0]), int(line[1]), int(line[2]), line[3].strip()))
    return rows


def _load_modality(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"Unexpected modality shape {arr.shape} in {path}")
    return arr.astype(float, copy=False)


def _frame_to_time_s(frames: np.ndarray, timestamps_ms: np.ndarray, frame: float) -> float:
    idx = int(np.searchsorted(frames, frame, side="left"))
    idx = min(max(idx, 0), frames.size - 1)
    return float((timestamps_ms[idx] - timestamps_ms[0]) / 1000.0)


def load_raw_workout(data_dir: Path, workout_id: str, fs: float = FS) -> Workout:
    """Load one workout and resample both watches onto a common `fs` Hz grid."""
    folder = Path(data_dir) / workout_id
    loaded: list[tuple[int, np.ndarray]] = []
    channel_ok = np.zeros(12, dtype=bool)
    ref_arr: np.ndarray | None = None
    for d_i, device in enumerate(("sw_l", "sw_r")):
        for m_i, modality in enumerate(("acc", "gyr")):
            path = folder / f"{workout_id}_{device}_{modality}.npy"
            arr = _load_modality(path)
            col0 = (d_i * 6) + (m_i * 3)
            if arr is None or arr.shape[0] < 8:
                continue
            loaded.append((col0, arr))
            channel_ok[col0 : col0 + 3] = True
            if ref_arr is None:
                ref_arr = arr
    if ref_arr is None:
        raise FileNotFoundError(f"No usable watch IMU found for {workout_id} in {folder}")

    ref_frames = ref_arr[:, 0]
    ref_ts = ref_arr[:, 1]
    t0_ms = float(ref_ts[0])
    # Common grid in seconds from the reference stream's first sample (label clock).
    t_end = float((ref_ts[-1] - t0_ms) / 1000.0)
    ref_t = np.arange(0.0, t_end + 0.5 / fs, 1.0 / fs)
    imu = np.zeros((ref_t.size, 12), dtype=float)
    for col0, arr in loaded:
        t = (arr[:, 1] - t0_ms) / 1000.0
        imu[:, col0 : col0 + 3] = np.column_stack(
            [np.interp(ref_t, t, arr[:, 2 + j], left=arr[0, 2 + j], right=arr[-1, 2 + j]) for j in range(3)]
        )

    raw_labels = load_labels(folder / f"{workout_id}_labels.csv")
    sets = [
        SetAnnotation(
            start_s=_frame_to_time_s(ref_frames, ref_ts, start),
            end_s=_frame_to_time_s(ref_frames, ref_ts, end),
            n_reps=n_reps,
            exercise=exercise,
        )
        for start, end, n_reps, exercise in raw_labels
        if end > start and n_reps > 0
    ]
    return Workout(
        workout_id=workout_id,
        split=SPLIT_OF.get(workout_id, "unknown"),
        fs=fs,
        time=ref_t,
        imu=imu,
        channel_ok=channel_ok,
        sets=sets,
    )


def processed_path(processed_dir: Path, workout_id: str) -> Path:
    return Path(processed_dir) / f"{workout_id}.npz"


def save_processed(workout: Workout, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        workout_id=workout.workout_id,
        split=workout.split,
        fs=np.float64(workout.fs),
        time=workout.time.astype(np.float32),
        imu=workout.imu.astype(np.float32),
        channel_ok=workout.channel_ok,
        set_start=np.array([s.start_s for s in workout.sets], dtype=np.float32),
        set_end=np.array([s.end_s for s in workout.sets], dtype=np.float32),
        set_reps=np.array([s.n_reps for s in workout.sets], dtype=np.int16),
        set_exercise=np.array([s.exercise for s in workout.sets]),
    )


def load_processed(path: Path) -> Workout:
    with np.load(path, allow_pickle=False) as data:
        sets = [
            SetAnnotation(
                start_s=float(start),
                end_s=float(end),
                n_reps=int(n_reps),
                exercise=str(exercise),
            )
            for start, end, n_reps, exercise in zip(
                data["set_start"], data["set_end"], data["set_reps"], data["set_exercise"], strict=True
            )
        ]
        return Workout(
            workout_id=str(data["workout_id"]),
            split=str(data["split"]),
            fs=float(data["fs"]),
            time=np.asarray(data["time"], dtype=float),
            imu=np.asarray(data["imu"], dtype=float),
            channel_ok=np.asarray(data["channel_ok"], dtype=bool),
            sets=sets,
        )


def preprocess_dataset(
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    *,
    fs: float = FS,
    force: bool = False,
) -> list[Path]:
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    processed_dir = Path(processed_dir) if processed_dir is not None else default_processed_dir()
    processed_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for workout_id in WORKOUT_IDS:
        dest = processed_path(processed_dir, workout_id)
        if dest.is_file() and not force:
            written.append(dest)
            continue
        if not workout_raw_complete(data_dir, workout_id):
            raise FileNotFoundError(
                f"Raw files for {workout_id} are missing under {data_dir}. Run: imu-exercise-reps download"
            )
        workout = load_raw_workout(data_dir, workout_id, fs=fs)
        save_processed(workout, dest)
        written.append(dest)
        print(
            f"  {workout_id}: {workout.duration_s / 60:.1f} min, "
            f"{len(workout.sets)} sets, {sum(s.n_reps for s in workout.sets)} reps"
        )
    return written


def load_workouts(processed_dir: Path | None = None, workout_ids: tuple[str, ...] | None = None) -> list[Workout]:
    processed_dir = Path(processed_dir) if processed_dir is not None else default_processed_dir()
    ids = workout_ids if workout_ids is not None else WORKOUT_IDS
    workouts = []
    for workout_id in ids:
        path = processed_path(processed_dir, workout_id)
        if not path.is_file():
            raise FileNotFoundError(f"Processed file not found: {path}. Run: imu-exercise-reps preprocess")
        workouts.append(load_processed(path))
    return workouts


def workouts_for_split(workouts: list[Workout], split: str) -> list[Workout]:
    if split == "train":
        keep = set(TRAIN_WORKOUTS)
    elif split == "val":
        keep = set(VAL_WORKOUTS)
    elif split == "seen_test":
        keep = set(SEEN_TEST_WORKOUTS)
    elif split == "cross_subject":
        keep = set(CROSS_SUBJECT_WORKOUTS)
    elif split == "train_val":
        keep = set(TRAIN_WORKOUTS + VAL_WORKOUTS)
    else:
        raise ValueError(f"Unknown split {split}")
    return [w for w in workouts if w.workout_id in keep]
