# imu-exercise-reps evaluation summary

Official MM-Fit session split of Strömbäck, Huang, and Radu (2020), §5.1.2. The primary test set is the **cross-subject** split (workouts w00, w05, w12, w13, w20): participants in those sessions are not present in train or validation. The seen-subject test is reported only as a reference.

The compact TCN was trained with seed 42 for 16 epochs (best validation frame-F1 0.515; set threshold 0.50). The classical segmenter threshold was 0.191, chosen on the validation workouts only.

## Repetition counting given ground-truth set bounds

Each method is given the annotated start and end of a set and predicts only the repetition count. This is the protocol used for the signal-processing baseline in the MM-Fit paper.

| Split | Method | Sets | MAE | Exact | Within 1 | Within 2 |
|-------|--------|-----:|----:|------:|---------:|---------:|
| cross_subject | peak_pca | 139 | 0.58 | 74.8% | 91.4% | 94.2% |
| cross_subject | tcn | 139 | 4.62 | 17.3% | 32.4% | 41.7% |
| seen_test | peak_pca | 90 | 0.16 | 86.7% | 97.8% | 100.0% |
| seen_test | tcn | 90 | 5.09 | 20.0% | 35.6% | 41.1% |
| all | peak_pca | 616 | 0.33 | 78.6% | 95.1% | 97.6% |
| all | tcn | 616 | 4.97 | 16.4% | 33.0% | 39.6% |

## End-to-end set segmentation and counting (cross-subject)

Sets are detected from the continuous dual-watch recording. A predicted set is a true positive when its intersection-over-union with a unique ground-truth set is at least 0.5. End-to-end counting matches those sets and treats missed or false sets as count errors. `tcn_peak` uses the TCN set boundaries with the classical peak counter inside each predicted set; it is the recommended pipeline. `tcn` uses the weakly supervised repetition head instead.

| Method | Set P | Set R | Set F1 | Mean IoU | Frame F1 | E2E MAE | E2E exact | E2E ±1 |
|--------|------:|------:|-------:|---------:|---------:|--------:|----------:|-------:|
| peak_pca | 0.297 | 0.653 | 0.404 | 0.712 | 0.561 | 6.07 | 5.3% | 13.2% |
| tcn | 0.896 | 0.979 | 0.934 | 0.894 | 0.923 | 4.68 | 13.0% | 30.4% |
| tcn_peak | 0.896 | 0.979 | 0.934 | 0.894 | 0.923 | 1.66 | 38.7% | 64.3% |

## Cross-subject counting by exercise (ground-truth set bounds)

| Exercise | peak_pca MAE | peak_pca exact | TCN MAE | TCN exact | Sets |
|----------|-------------:|---------------:|--------:|----------:|-----:|
| Squats | 0.47 | 60.0% | 4.47 | 20.0% | 15 |
| Lunges | 0.13 | 93.3% | 9.20 | 0.0% | 15 |
| Bicep curls | 2.15 | 76.9% | 7.62 | 0.0% | 13 |
| Sit-ups | 0.33 | 66.7% | 5.33 | 0.0% | 15 |
| Push-ups | 0.27 | 80.0% | 2.60 | 13.3% | 15 |
| Triceps extensions | 1.07 | 73.3% | 5.73 | 0.0% | 15 |
| Dumbbell rows | 0.47 | 73.3% | 2.87 | 33.3% | 15 |
| Jumping jacks | 0.08 | 91.7% | 0.58 | 58.3% | 12 |
| Shoulder press | 0.83 | 33.3% | 3.58 | 8.3% | 12 |
| Lateral raises | 0.00 | 100.0% | 3.33 | 50.0% | 12 |

Fold-level tables are in `counts.csv`, `counts_by_exercise.csv`, and `segmentation.csv`.
