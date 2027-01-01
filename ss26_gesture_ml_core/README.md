# NumPy Neural Network from Scratch

A small, modular machine-learning framework written in pure **NumPy**, with no PyTorch, TensorFlow,
or scikit-learn. It implements forward and backward propagation, losses, three gradient-descent
optimizers, PCA, and training visualizations, and it can be installed with pip.

It powers the [gesture-controlled slideshow](../gesture_detection) in this repository,
a real-time webcam gesture classifier.

## Features

| Module | Contents |
|---|---|
| `layers.py` | `LinearLayer` (fully connected), `ReLULayer` |
| `losses.py` | `MeanSquaredError`, `CrossEntropySoftmax` (combined softmax and cross-entropy gradient) |
| `optimizers.py` | `VanillaGD`, `MomentumGD`, `Adam`, all with optional L2 `weight_decay` |
| `models.py` | `NeuralNetwork` container: forward, backward, predict, and `save_weights` / `load_weights` |
| `preprocessing.py` | `PCA` with a fixed component count or a target variance ratio (`fit`, `transform`, `inverse_transform`) |
| `visualizations.py` | `ProgressVisualizer`: loss, accuracy, and F1 curves, confusion matrices, multi-model comparison plots |

**Design:** the components don't depend on each other. A layer doesn't know which optimizer
updates it, and an optimizer doesn't know which loss produced the gradients, so any part can be
swapped without touching the rest.

## Installation

```bash
pip install "git+https://github.com/DevikaAjikumar/gesture-controlled-slideshow.git#subdirectory=ss26_gesture_ml_core"
```

This installs the package as `ss26_gesture_ml_core`. Dependencies: numpy, matplotlib, seaborn.
The package name comes from the course project; it is the folder name the code imports.

## Quick start

```python
import numpy as np
from ss26_gesture_ml_core.layers import LinearLayer, ReLULayer
from ss26_gesture_ml_core.losses import CrossEntropySoftmax
from ss26_gesture_ml_core.optimizers import Adam
from ss26_gesture_ml_core.models import NeuralNetwork

model = NeuralNetwork([
    LinearLayer(n_inputs=2, n_neurons=16),
    ReLULayer(),
    LinearLayer(n_inputs=16, n_neurons=3),
])
loss_fn = CrossEntropySoftmax()
optimizer = Adam(learning_rate=0.001)

for epoch in range(200):
    probs = loss_fn.forward(model.forward(X))   # softmax probabilities
    loss = loss_fn.calculate_loss(y)
    model.backward(loss_fn.backward(y))

    optimizer.begin_step()                      # Adam only: advance the time step
    for layer in model.layers:
        if hasattr(layer, "dweights"):
            optimizer.update_layer(layer)

model.save_weights("my_model")                  # reload later with model.load_weights(...)
predictions = model.predict(X_new, loss_fn)
```

`VanillaGD` and `MomentumGD` work the same way without `begin_step()`.

### PCA

```python
from ss26_gesture_ml_core.preprocessing import PCA

pca = PCA(n_components=0.95)            # keep 95% of the variance
X_train_reduced = pca.fit_transform(X_train)
X_val_reduced = pca.transform(X_val)    # fit on the training data only, to avoid leakage
print(pca.n_components_, pca.explained_variance_ratio_.sum())
```

### Visualization

```python
from ss26_gesture_ml_core.visualizations import ProgressVisualizer

ProgressVisualizer.save_training_history(history, "run_a")   # stores the raw metric data
ProgressVisualizer.plot_single_model_metrics(history)        # loss, accuracy, and F1 over epochs
ProgressVisualizer.plot_confusion_matrix(y_true, y_pred, class_names)
ProgressVisualizer.compare_multiple_models({"run_a": history_a, "run_b": history_b})
```

## Examples

Run these from the directory that contains the package folder:

```bash
python -m ss26_gesture_ml_core.Examples.test_framework
```

This trains a small network on a synthetic 3-class problem and produces every visualization.

```bash
python -m ss26_gesture_ml_core.Examples.test_o2_o3
```

This shows PCA and the optimizer variants.

For real data, the [gesture-controlled-slideshow](https://github.com/DevikaAjikumar/gesture-controlled-slideshow)
project uses this framework for an 18-configuration hyperparameter search and for live
inference.

## Team and contributions

Built by **Devika Ajikumar** and **Anwin David** for the Machine Learning course at the University
of Würzburg, where ML libraries such as PyTorch, scikit-learn, and SciPy were not allowed.

* **Devika Ajikumar:** framework architecture, layers, losses, `NeuralNetwork`, `VanillaGD`,
  weight decay, `ProgressVisualizer`, and packaging
* **Anwin David:** `PCA`, `MomentumGD`, and `Adam`
