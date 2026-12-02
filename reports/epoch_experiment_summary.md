# Hand Gesture Controller: Training and Live Test Summary

**Prepared:** December 1, 2026  
**Purpose:** Summarize the 100-epoch training run and compare its epoch-50/epoch-100 metrics and live controller performance.

## Current evidence and limitation

The first 50-epoch training run did not have a saved log, and its checkpoint could not be confirmed. This report now includes epoch 50 from the completed 100-epoch run, which is directly comparable to that run's epoch 100 because both values come from the same training process and data split.

The original shutdown accuracy calculation failed due to an image-transform mismatch. The evaluator was corrected and that older checkpoint was evaluated again for a baseline. The same held-out test set was evaluated successfully after the 100-epoch run.

## Live controller session

The session report was created from the controller run recorded on December 1, 2026. It used camera index 2, keyboard control enabled, a confidence threshold of 0.50, and a 3-frame debounce.

| Measure | Observed result |
|---|---:|
| Session duration | 121.4 s (about 2 min 1 s) |
| Frames processed | 1,618 |
| Average frame rate | 13.33 FPS |
| Frames with no hand detected | 785 (48.52%) |
| Frames with at least one hand detected | 833 (51.48%) |
| Hand detection latency | mean 22.64 ms; median 21.84 ms; p95 30.05 ms; max 58.24 ms |
| Gesture classifier inference latency | mean 29.36 ms; median 30.56 ms; p95 33.70 ms; max 60.13 ms; 1,584 predictions |
| Full frame-loop latency | mean 71.35 ms; median 75.56 ms; p95 91.51 ms; max 581.74 ms |
| Keyboard events | 92 key-down and 92 key-up events |
| Live predictions accepted by confidence/key mapping | 1,359 of 1,584 (85.80%) |
| Mean confidence across live predictions | 77.1% |

The hand frame percentage is the share of captured frames where MediaPipe returned at least one hand. It is not gesture accuracy. Latency figures are measurements from this camera session and may vary with camera, lighting, computer load, and number of hands in frame. The 1,584 classifier predictions can exceed the 833 hand-positive frames because a frame can contain two hands.

The most frequent live prediction was `right_open_palm` (420 predictions, 26.5%), followed by `right_two_fingers` (388, 24.5%). Prediction counts describe what the model output during this session; without frame-by-frame ground-truth labels, they do not tell us how often those predictions were correct.

### Live-session comparison

| Measure | Earlier session | After 100-epoch run | Change |
|---|---:|---:|---:|
| Average frame rate | 10.06 FPS | 13.33 FPS | +32.5% |
| Mean hand-detection latency | 56.06 ms | 22.64 ms | -59.6% |
| Mean classifier inference latency | 151.64 ms | 29.36 ms | -80.6% |
| Mean full frame-loop latency | 94.79 ms | 71.35 ms | -24.7% |
| Frame-loop p95 latency | 364.25 ms | 91.51 ms | -74.9% |

The later run was measurably smoother by FPS and latency. This is an observed difference between two sessions, not proof that training for more epochs caused the speedup: epoch count changes model weights, not the ResNet-18 architecture, and camera conditions and computer load can vary between sessions.

## Dataset used for evaluation

The local combined test folder contains 355 labeled hand crops across 10 side-specific gesture classes. The matching training folder contains 762 crops. The held-out test class counts were:

| Class | Test images |
|---|---:|
| left_fist | 35 |
| left_one_finger | 36 |
| left_open_palm | 51 |
| left_thumbs_up | 41 |
| left_two_fingers | 40 |
| right_fist | 18 |
| right_one_finger | 28 |
| right_open_palm | 43 |
| right_thumbs_up | 31 |
| right_two_fingers | 32 |
| **Total** | **355** |

Offline accuracy from this test folder evaluates classification on prepared hand crops. It does not measure camera hand detection, handedness assignment, or end-to-end game control. The training script currently checks this test set each epoch, so its epoch-by-epoch `test_accuracy` should be described as repeated held-out evaluation; repeated tuning decisions against it can make it less independent as a final benchmark.

## Offline evaluation of the pre-100 checkpoint

The corrected evaluation classified **184 of 355 crops correctly: 51.83% accuracy**. Macro precision was 51.14%, macro recall 52.25%, and macro F1 50.58%. These metrics apply to the checkpoint saved as `models/hand_controller_mediapipe.pth` before the 100-epoch run, whose file timestamp was November 15, 2026. It could not be confirmed as the output of the earlier reported 50-epoch run.

Class-level results show uneven performance: `left_thumbs_up` had the highest F1 (80.52%, 31/41 correct), while `right_two_fingers` had the lowest recall (18.75%, 6/32 correct). The confusion matrix also shows `left_fist` was predicted as `right_fist` 14 times out of 35, suggesting that side-specific classification needs attention. See the full per-class scores and confusion matrix in the session JSON.

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| left_fist | 42.4% | 40.0% | 41.2% | 35 |
| left_one_finger | 36.6% | 41.7% | 39.0% | 36 |
| left_open_palm | 61.0% | 49.0% | 54.3% | 51 |
| left_thumbs_up | 86.1% | 75.6% | 80.5% | 41 |
| left_two_fingers | 53.8% | 35.0% | 42.4% | 40 |
| right_fist | 38.9% | 77.8% | 51.9% | 18 |
| right_one_finger | 50.0% | 39.3% | 44.0% | 28 |
| right_open_palm | 61.5% | 74.4% | 67.4% | 43 |
| right_thumbs_up | 62.9% | 71.0% | 66.7% | 31 |
| right_two_fingers | 18.2% | 18.8% | 18.5% | 32 |

## Offline evaluation after 100 epochs

The new checkpoint classified **179 of 355 crops correctly: 50.42% accuracy**. Macro precision was 51.01%, macro recall 51.22%, and macro F1 49.43%. Compared with the pre-100 checkpoint, accuracy decreased by 1.41 percentage points (five fewer correct crops). The detailed confusion matrix is in the latest session JSON.

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| left_fist | 59.3% | 45.7% | 51.6% | 35 |
| left_one_finger | 31.2% | 27.8% | 29.4% | 36 |
| left_open_palm | 63.2% | 47.1% | 53.9% | 51 |
| left_thumbs_up | 85.7% | 58.5% | 69.6% | 41 |
| left_two_fingers | 51.7% | 37.5% | 43.5% | 40 |
| right_fist | 34.1% | 77.8% | 47.5% | 18 |
| right_one_finger | 48.0% | 42.9% | 45.3% | 28 |
| right_open_palm | 61.8% | 79.1% | 69.4% | 43 |
| right_thumbs_up | 52.5% | 67.7% | 59.2% | 31 |
| right_two_fingers | 22.5% | 28.1% | 25.0% | 32 |

## Training run results

The completed run used the CPU, 762 training images, 355 test images, and all 10 side-specific classes. It ran from 7:04 PM to 9:55 PM on December 1, 2026, for 10,256.7 seconds (about 2 hours 50 minutes 57 seconds). The same held-out test split was evaluated after each epoch.

| Metric | Epoch 50 | Epoch 100 |
|---|---:|---:|
| Training loss | 0.000294 | 0.000126 |
| Training accuracy | 100.00% | 100.00% |
| Test accuracy | 50.14% (178/355) | 50.42% (179/355) |
| Epoch duration | 113.96 s | 83.61 s |

From epoch 50 to epoch 100, test accuracy increased by 0.28 percentage points (one additional correct test image), while training accuracy stayed at 100%. The gap between perfect training accuracy and roughly 50% test accuracy indicates the model is fitting the training examples much more successfully than it generalizes to this held-out set. More epochs did not produce a meaningful test-accuracy gain in this run.

The previous saved-checkpoint baseline was 51.83% (184/355), compared with 50.42% after this run. That older checkpoint could not be confirmed as the first 50-epoch run, so the strongest comparison is the epoch-50 versus epoch-100 result above from the same run.

## Source files

- Earlier live-session measurements and pre-100 baseline evaluation: `reports/controller_sessions/controller_session_20261201T235206879695Z.json`
- New live-session measurements and evaluation: `reports/controller_sessions/controller_session_20261202T030753678834Z.json`
- 100-epoch metrics: `reports/training_runs/20261202T000442648283Z_hand_controller_mediapipe_epochs.csv`
- 100-epoch run metadata: `reports/training_runs/20261202T000442648283Z_hand_controller_mediapipe_run.json`
- Model used by the latest session: `models/hand_controller_mediapipe.pth`
- Training and evaluation code: `train_gestures.py`
- Live controller and shutdown report code: `play_gestures.py`
