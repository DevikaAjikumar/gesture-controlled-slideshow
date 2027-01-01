# Gesture-Controlled Slideshow

Control a Reveal.js slideshow with arm gestures in front of a webcam. A neural network **written
from scratch in NumPy** (no PyTorch, TensorFlow, or scikit-learn) classifies each movement as
`swipe_left`, `swipe_right`, `rotate`, or `idle` in real time.

This was a team project for the Machine Learning course at the University of Würzburg, built by
**Devika Ajikumar** and **Anwin David**.

## What's in this repository

| Folder | Contents |
|---|---|
| [`gesture_detection/`](gesture_detection) | The application: pose extraction, feature engineering, training and hyperparameter search, live slideshow control, and offline evaluation |
| [`ss26_gesture_ml_core/`](ss26_gesture_ml_core) | The NumPy machine-learning framework: layers, losses, optimizers, PCA, and training visualizations |

`ss26_gesture_ml_core` is the Python package name used by the course project, which is why the
folder keeps that name.

## Highlights

* End-to-end pipeline: video → pose landmarks → engineered features → classifier → live slideshow events
* A modular framework with forward and backward propagation, three optimizers, PCA, and plots,
  all in pure NumPy
* 18-configuration hyperparameter search, ranked by validation macro-F1
* On an unseen person's reference video: **6/6 gestures detected, with no false or duplicate events**

## Quick start

Requires Python 3.12.

```bash
cd gesture_detection
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt  # also installs the framework from ../ss26_gesture_ml_core
```

Details, results, engineering notes, and the live-demo commands are in
[`gesture_detection/README.md`](gesture_detection/README.md). The framework's API and examples are
in [`ss26_gesture_ml_core/README.md`](ss26_gesture_ml_core/README.md).

## Contributions

* **Devika Ajikumar:** feature engineering, neural network, training pipeline and hyperparameter
  search, live slideshow control, and the core of the NumPy framework (layers, losses, model,
  visualization)
* **Anwin David:** offline performance evaluation, PCA and optimizer experiments, and the
  momentum/Adam optimizers and PCA in the framework

Some files come from the course's starter material; they are listed under Credits in
[`gesture_detection/README.md`](gesture_detection/README.md#credits).
