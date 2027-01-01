# Gesture-Controlled Slideshow

Control a Reveal.js slideshow with arm gestures in front of a webcam. Body pose is tracked with
MediaPipe, and a neural network **written from scratch in NumPy** classifies each movement as
`swipe_left`, `swipe_right`, `rotate`, or `idle` in real time.

No PyTorch, TensorFlow, or scikit-learn. The network, training loop, optimizers, and evaluation all
run on [the NumPy framework in this repository](../ss26_gesture_ml_core), a small ML framework
built for this project.

**Highlights**

* End-to-end pipeline: video → pose landmarks → engineered features → classifier → live slideshow events
* 18-configuration hyperparameter search (architecture × optimizer × weight decay), ranked by validation macro-F1
* On an unseen person's reference video: **6/6 gestures detected, with no false or duplicate events**
* Documented debugging of real-world failure modes (see [Engineering notes](#engineering-notes))

## How it works

```
webcam / video ─► MediaPipe Pose ─► 30-frame window ─► feature engineering ─► NumPy MLP ─► postprocessing ─► slideshow
                  (33 landmarks)                        (1680 features)        (softmax)    (threshold,
                                                                                             cooldown)
```

1. **Pose extraction:** MediaPipe returns 33 body landmarks per frame with a visibility score.
2. **Feature engineering** (`preprocess.py`): landmark selection, centering on the shoulder midpoint,
   elbow angles, frame-to-frame velocity, smoothing, normalization, and masking of the passive arm.
   A 30-frame window is flattened into 1680 features.
3. **Classification:** a fully connected network (ReLU hidden layers, softmax cross-entropy) built
   with the custom framework.
4. **Postprocessing** (`model_config.py`): confidence threshold, minimum wrist motion, landmark
   visibility check, and a cooldown so each gesture fires exactly one event.
5. **Slideshow:** detected gestures are POSTed to a FastAPI server, which pushes them to the
   browser over a WebSocket.

## Results

The dataset is small: 123 labeled gesture windows (idle 64, swipe_left 22, swipe_right 23,
rotate 14) recorded by two people.

* **Training:** stratified 80/20 split. Only the training split is augmented with jitter for the
  minority classes. Each run is checkpointed at its best validation-loss epoch.
* **Search:** 3 architectures × 3 optimizers (vanilla GD, momentum, Adam) × 2 weight-decay values.
  Full table: [`training_results/hyperparameter_search_results.csv`](training_results/hyperparameter_search_results.csv)
* **Validation:** the best configuration (hidden layers 32 → 16, vanilla GD) reached 1.00 macro-F1
  on the 25-sample validation split. With so little data that number alone isn't convincing, so
  the model was also tested on a reference video of a person who isn't in the training data:
  **6 of 6 gestures were detected, with no wrong or redundant events.**

| Learning curves (validation) | Confusion matrix (validation) |
|---|---|
| ![Learning curves](single_model_metrics.png) | ![Confusion matrix](confusion_matrix.png) |

![Comparison of the top 5 configurations](model_comparison.png)

## Engineering notes

Validation scores were high, but the live webcam exposed problems the validation split couldn't.
The main ones, in order:

* **Occluded landmarks:** MediaPipe never says "no data". An out-of-frame wrist still gets a
  jittery (x, y, z) guess with low visibility. Predictions now require at least one wrist with
  average visibility above 0.5.
* **Left vs. right arm confusion came from normalization.** Standardizing every feature column
  separately scaled a barely-moving wrist's noise up to look as active as the moving one. Two
  fixes failed:
  * shared left/right scaling scored 0/20 on the reference video
  * adding a motion-shape feature (log of path length over net displacement) scored worse, 7/20,
    likely because 1684 features on only 123 samples is too many

  The fix that worked was **masking the passive arm**: in each window, zero out the features of
  whichever wrist moved less. A check before retraining showed the heuristic picked the correct
  arm for every sample. The retrained model scored 6/6 on the reference video.
* **No "none of the above" class:** softmax always picks one of the four classes, so reaching for
  the keyboard can look like a gesture. Requiring several consecutive hits cost true detections
  (20/20 → 17/20), so the real fix is more `idle` data with natural movement. This is a known
  limitation.
* **Cooldown tuning:** the scripted evaluation has gestures as close as about 49 frames apart, so
  it keeps a 30-frame cooldown. The live demo uses 60 frames for a calmer feel.

## Getting started

Requires **Python 3.12** (`mediapipe==0.10.14` is pinned).

```bash
cd gesture_detection
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt  # also installs the NumPy framework from ../ss26_gesture_ml_core
```

**Live demo:** run each command in its own terminal from the `gesture_detection` folder, then open http://127.0.0.1:8800

```bash
python slideshow/slideshow_server.py
```

```bash
python slideshow/control_slideshow.py
```

**Offline evaluation on a recorded pose CSV:**

```bash
python performance_evaluation/log_emitted_events_to_csv.py --import-csv-file=input.csv --export-csv-file=events.csv
```

```bash
python performance_evaluation/local_score_check.py --predicted-events-csv=events.csv --ground-truth-csv=ground_truth.csv
```

The evaluation reads frames strictly in order and never looks ahead, as it would live.

**Retrain the model** (runs the hyperparameter search and writes `final_model_weights.npz`):

```bash
python train_final_model.py
```

```bash
python optional_experiments.py
```

The second script compares PCA and the three optimizers on this dataset. Results go to
`optional_results/`.

## Repository layout

| Path | Purpose |
|---|---|
| `preprocess.py` | Feature engineering from raw landmarks |
| `model_config.py` | Shared architecture, labels, and postprocessing thresholds |
| `train_final_model.py` | Train/validation split, augmentation, hyperparameter search, final model |
| `slideshow/control_slideshow.py` | Live webcam gesture control |
| `performance_evaluation/` | Offline event logging and local scoring |
| `optional_experiments.py` | PCA and optimizer comparison |
| `process_videos/` | Pose extraction scripts and ELAN gesture annotations |
| `demo_data/` | The extracted pose-landmark dataset (`gesture_data_team47.csv`). The source videos are not included in this repository |
| `training_results/` | Hyperparameter search log and saved training histories |

## Team and contributions

Built by **Devika Ajikumar** and **Anwin David** as a team project for the Machine Learning course
at the University of Würzburg (HCI chair).

* **Devika Ajikumar:** feature engineering, neural network, training pipeline and hyperparameter
  search, live slideshow control, and the core of the NumPy framework (layers, losses, model,
  visualization)
* **Anwin David:** offline performance evaluation, PCA and optimizer experiments, and the
  momentum/Adam optimizers and PCA in the framework

## Credits

Some files come from the course's starter material and are used largely unchanged:

* `process_videos/helpers/`, `process_videos/live_video_feed.py`, `process_videos/keypoint_mapping.yml`:
  MediaPipe pose-extraction helpers.
* `slideshow/slideshow_server.py`, `slideshow/control_slideshow_example.py`, `slideshow/static/`:
  the Reveal.js slideshow server and web client, including the sample slide images.

`process_videos/video_to_csv.py` and `slideshow/control_slideshow.py` started from that starter code
and were extended by us. The scoring formula in `performance_evaluation/local_score_check.py`
follows the course's evaluation rules. Everything else is our own work.
