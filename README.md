# imu-exercise-reps

Count **strength-training repetitions** and find **set boundaries** from a pair of wrist-worn IMUs.

The evaluation below was produced by the commands in [Reproduce](#reproduce) on the public [MM-Fit](https://mmfit.github.io/) dataset (Strömbäck, Huang, and Radu, 2020): 21 workout sessions, 616 sets, and 6,160 repetitions of ten gym exercises. The primary numbers use the authors' **cross-subject** session split: the five test workouts are from participants who never appear in training or validation. Raw recordings are not stored in this repository.

<p>
  <img src="figures/method_comparison.png" alt="Cross-subject counting MAE, set-segmentation F1, and end-to-end counting MAE for the peak-PCA baseline, the TCN, and the TCN-plus-peak pipeline" width="900">
</p>

## Quick start

```bash
git clone https://github.com/liuzijunnn-ops/imu-exercise-reps.git
cd imu-exercise-reps
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
imu-exercise-reps demo      # synthetic workout; also: python -m imu_exercise_reps demo
pytest
```

The demo is a smoke test on a synthetic workout, not the MM-Fit evaluation below. GitHub Actions runs `pytest` and `imu-exercise-reps demo` on Python 3.10 and 3.12. Full reproduction is in [Reproduce](#reproduce).

## Problem

A watch can already record acceleration and angular velocity at the wrist. Turning that stream into a workout log still takes two decisions that people usually make by eye: when a set starts and ends, and how many repetitions were in it. Activity labels alone are not enough. The rest periods in a real session contain walking, racking weights, and other bursts of motion, and some exercises (alternating biceps curls, for example) do not look the same at the two wrists.

This repository asks a concrete question on public data: given only the two wrist watches in MM-Fit, how well can a classical peak counter and a compact temporal convolutional network recover set boundaries and repetition counts on participants who were never seen in training?

## Methods

### Data

MM-Fit records full-body home workouts with two Mobvoi TicWatch Pro watches (accelerometer and gyroscope at 100 Hz), a smartphone, an earbud, and time-synchronised video. This toolkit uses **only the two watches**. Streams are resampled to **50 Hz**, the inertial rate used in the MM-Fit paper, and stacked into a 12-channel signal (left and right, accelerometer in m/s² and gyroscope in rad/s).

Labels are the official set annotations: start frame, end frame, repetition count, and exercise name, converted onto the watch clock through the synchronised video-frame index. There are no per-repetition timestamps, so counting is evaluated against the integer count of each set, and segmentation is evaluated against the start and end of each set.

The ten exercises are squats, lunges, alternating biceps curls, sit-ups, push-ups, triceps extensions, dumbbell rows, jumping jacks, seated shoulder press, and lateral raises. Participants were asked to perform ten repetitions per set; a few sets differ because of miscounting.

### Classical baseline (Peak + PCA)

Set segmentation scores each instant by motion energy (deviation of accelerometer magnitude and gyroscope magnitude from a 2 s local mean) multiplied by a local autocorrelation periodicity score in a 0.6–5 s lag range. The score is thresholded, gaps shorter than 2.5 s are merged, and segments shorter than 4 s are dropped. The threshold is chosen on the **validation workouts only**.

Repetition counting follows the signal-processing family used by Morris et al. (RecoFit) and re-implemented for MM-Fit (§4.4): standardise the set slice, smooth with a 0.31 s cubic Savitzky–Golay filter, project onto the first principal component, take local maxima, suppress neighbours within 0.75 of a locally estimated period, and drop peaks below half of the 40th percentile of the remaining amplitudes. Minimum and maximum repetition durations are fixed *a priori* from typical gym cadences; they are not tuned on the test workouts.

Biceps curls in MM-Fit are performed with **alternating arms**. A joint PCA projection of both watches tends to lock onto the two-curl cycle and under-count by about half. When the exercise label is known (the oracle-set protocol), the baseline therefore counts each watch independently and merges the peak times. That rule is taken from the documented protocol, not from a test-set search.

### Compact TCN

A fully convolutional temporal model with 50,930 parameters maps the 12-channel stream to two per-sample heads: the probability of being inside a set, and a weakly supervised repetition pulse. Four residual dilated temporal blocks (dilations 1, 2, 4, 8) sit on a 48-channel stem. Training uses 16 s windows with a 4 s hop, Adam at 10⁻³, binary cross-entropy with a positive-class weight on the set head, and Gaussian pulses (σ = 0.12 s) at classical peak times as weak repetition targets, with a uniform-in-set fallback when the classical count is far from the label. Early stopping uses validation window frame-F1; the set-probability threshold is then chosen on the validation workouts to maximise interval F1 (IoU ≥ 0.5). The random seed is 42.

The TCN set head generalises well to unseen participants. The weakly supervised repetition head does not: given ground-truth set bounds it is substantially worse than the classical counter. The **recommended pipeline** is therefore TCN set boundaries with the Peak+PCA counter inside each predicted set (`tcn_peak` in the tables).

### Protocol

The official session assignment from Strömbäck, Huang, and Radu (2020), §5.1.2:

| Split | Workout IDs |
|-------|-------------|
| Train | w01, w02, w03, w04, w06, w07, w08, w16, w17, w18 |
| Validation | w14, w15, w19 |
| Seen-subject test (reference only) | w09, w10, w11 |
| **Cross-subject test (primary)** | **w00, w05, w12, w13, w20** |

The cross-subject workouts are from participants who do not appear in train, validation, or the seen-subject test. The public release does not include a complete workout-to-subject map for the other 16 sessions, so this repository uses the authors' fixed held-out-subject split rather than a 10-fold leave-one-subject-out.

Two counting protocols are reported:

- **Oracle sets.** The method is given the annotated start and end of each set and predicts only the count. This is the protocol used for the signal-processing baseline in the MM-Fit paper.
- **End-to-end.** Sets are detected from the continuous recording. A predicted set is a true positive when its intersection-over-union with a unique ground-truth set is at least 0.5. Missed and false sets are counted as errors (predicted or true count against zero). End-to-end scores are means over the held-out workouts.

## Dataset and licence

[Strömbäck, D., Huang, S., and Radu, V. (2020). MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices. *Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*, 4(4), 168.](https://doi.org/10.1145/3432701)

The inertial archive is distributed by the authors at [mmfit.github.io](https://mmfit.github.io/) (`https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip`, 1.74 GB). The download command below range-reads only the two watch accelerometer/gyroscope streams and the label CSVs (about 0.34 GB compressed, 21 workouts). A separately published RGB video subset is on [Zenodo](https://doi.org/10.5281/zenodo.7672767) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The IMU zip on the project page does not carry an SPDX licence identifier; it is the copy the authors made publicly available with the paper, and it is **not redistributed** here. Please cite Strömbäck et al. (2020) if you use the data.

## Results

Mean values below come from [`results/`](results/), generated by the commands in [Reproduce](#reproduce).

### Repetition counting given ground-truth set bounds

On **all 616 sets** (no training is required for Peak+PCA; this is the paper's counting protocol):

| Method | Sets | MAE | Exact | Within 1 | Within 2 |
|--------|-----:|----:|------:|---------:|---------:|
| Peak + PCA | 616 | 0.33 | 78.6% | 95.1% | 97.6% |
| TCN rep. head | 616 | 4.97 | 16.4% | 33.0% | 39.6% |

The Peak+PCA figures are in the same range as the MM-Fit paper's best single-watch result (left-watch gyroscope: MAE 0.34, exact 73.4%, within 1 96.3%), using both watches and the alternating-curl rule above.

On the **cross-subject** test only (139 sets, 5 held-out sessions):

| Method | Sets | MAE | Exact | Within 1 | Within 2 |
|--------|-----:|----:|------:|---------:|---------:|
| Peak + PCA | 139 | 0.58 | 74.8% | 91.4% | 94.2% |
| TCN rep. head | 139 | 4.62 | 17.3% | 32.4% | 41.7% |

<p>
  <img src="figures/per_exercise_mae.png" alt="Cross-subject Peak+PCA repetition MAE by exercise, given ground-truth set bounds" width="900">
</p>

### End-to-end set segmentation and counting (cross-subject)

| Method | Set P | Set R | Set F1 | Mean IoU | Frame F1 | E2E MAE | E2E exact | E2E ±1 |
|--------|------:|------:|-------:|---------:|---------:|--------:|----------:|-------:|
| Peak + PCA | 0.297 | 0.653 | 0.404 | 0.712 | 0.561 | 6.07 | 5.3% | 13.2% |
| TCN (sets + reps) | 0.896 | 0.979 | 0.934 | 0.894 | 0.923 | 4.68 | 13.0% | 30.4% |
| **TCN sets + Peak** | **0.896** | **0.979** | **0.934** | **0.894** | **0.923** | **1.66** | **38.7%** | **64.3%** |

The energy-and-periodicity baseline is a weak set detector in the rest periods of a full workout, which is where most of its end-to-end counting error comes from. The TCN recovers set bounds on unseen participants with an interval F1 of 0.934. Putting the classical counter inside those bounds cuts end-to-end MAE from 6.07 to 1.66 repetitions per set. The remaining gap to the oracle-set MAE of 0.58 is mostly leftover boundary error, plus the fact that the end-to-end counter does not receive the exercise name and therefore cannot apply the alternating-curl rule.

<p>
  <img src="figures/set_segmentation.png" alt="Cross-subject set-segmentation precision, recall, F1, and frame F1" width="720">
</p>

<p>
  <img src="figures/example_workout.png" alt="Example excerpt of workout w00 with ground-truth sets, TCN set probability, and learned repetition pulses" width="900">
</p>

## Limitations

- Annotations give set bounds and a repetition *count*, not the time of each repetition. Timing error of individual reps is not evaluated.
- The weakly supervised TCN repetition head is not a competitive counter. The recommended system is TCN segmentation plus classical counting.
- End-to-end counting does not know the exercise class, so alternating biceps curls are counted with the generic period range.
- MM-Fit is a scripted home workout with two wrist watches. Results should not be assumed to transfer to a single watch, to machine-based or barbell lifts, or to a different population.
- The complete mapping from all 21 sessions to the ten participants is not in the public release; only the official held-out-subject test is used as a subject-independent protocol.

## Install

See [Quick start](#quick-start) for a complete install. Python 3.10 or later, plus a CPU or GPU build of PyTorch 2, is required. From an already-cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

If you prefer a CPU-only wheel for PyTorch, install it first from the official CPU index, then install this package.

## Reproduce

One command downloads the watch subset of MM-Fit if needed, resamples it, trains or reloads the TCN, and writes the tables and figures:

```bash
imu-exercise-reps run
```

Or step by step:

```bash
imu-exercise-reps download      # official zip, watch IMU + labels only, into data/raw/
imu-exercise-reps preprocess    # 50 Hz dual-watch arrays into data/processed/
imu-exercise-reps evaluate      # train or reload the TCN; write results/ and figures/
```

`evaluate` reloads `results/tcn.pt` when that file is present, so the published tables can be regenerated without retraining. Delete the checkpoint to train from scratch (seed 42, at most 18 epochs, early stopping). The checkpoint in this repository is the one used for the numbers above.

```bash
pytest -q                       # unit tests on synthetic signals; no download required
imu-exercise-reps demo          # tiny synthetic run and a demo figure
```

You can override data locations with `$IMU_EXERCISE_REPS_DATA` and `$IMU_EXERCISE_REPS_PROCESSED`.

## Repository layout

```
src/imu_exercise_reps/
  constants.py         # official splits, a priori cadence priors, sampling rate
  data.py              # range-download, resampling, processed cache
  signal_utils.py      # smoothing, PCA projection, autocorrelation
  baseline.py          # energy/periodicity sets; Peak+PCA counting
  model.py             # compact set/rep TCN
  train.py             # windowing, weak targets, training, inference
  evaluate.py          # official-split evaluation and summary writer
  metrics.py           # interval F1 and count scores
  plots.py             # figure writers
  synthetic.py         # bundled demo workouts
  cli.py               # imu-exercise-reps download | preprocess | evaluate | run | demo
tests/                 # unit tests and a CLI demo smoke test (no download)
.github/workflows/     # pytest + demo on Python 3.10 and 3.12
figures/               # method comparison, per-exercise MAE, set F1, example workout
results/               # CSVs, summary.md, and the TCN checkpoint used in this README
```

## Licence

The **code** in this repository is [MIT](LICENSE). The **dataset** remains with the MM-Fit authors and is not included here; see [Dataset and licence](#dataset-and-licence) for how to obtain and cite it.

## 中文简介

本仓库在公开的 MM-Fit 数据集上，用左右腕表的加速度计和陀螺仪做力量训练的组分割和次数统计。数据按论文官方划分，主结果来自交叉被试测试集（w00、w05、w12、w13、w20），这些场次的被试不出现在训练或验证中。原始数据需按作者提供的方式自行下载，不包含在仓库中。安装后可先运行 `imu-exercise-reps demo`，使用合成训练课，不下载 MM-Fit。

在已给出组起止时间的条件下，经典的主成分投影加峰值 / 自相关计数在全部 616 组上的平均绝对误差为 0.33 次，精确命中 78.6%，误差不超过 1 次的比例为 95.1%。交替弯举会按左右表分别计数再合并。能量加周期性的组分割在完整训练课中较弱（交叉被试组级 F1 为 0.404）。约 5.1 万参数的时序卷积网络把组级 F1 提高到 0.934，但弱监督的次数头并不好用。推荐流程是用该网络找组边界，再在预测出的组内使用经典计数器：交叉被试上端到端平均绝对误差从 6.07 降到 1.66 次/组。
