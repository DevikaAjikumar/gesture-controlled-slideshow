"""Train the final M1-M3/M6 gesture-classification model.

Loads the labeled training set, holds out a stratified validation split (the
previous version of this script trained on 100% of the data and evaluated on
that same data - which only measures memorization, not generalization), runs
a light hyperparameter search over network size / optimizer / L2 weight
decay, and saves the configuration that generalizes best (by validation
macro-F1) as ``final_model_weights.npz``.

Run from the repository root:

    python train_final_model.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_config import CLASS_TO_EVENT, WEIGHTS_PATH, build_model, macro_f1, stratified_split
from ss26_gesture_ml_core.layers import LinearLayer
from ss26_gesture_ml_core.losses import CrossEntropySoftmax
from ss26_gesture_ml_core.optimizers import Adam, MomentumGD, VanillaGD
from ss26_gesture_ml_core.visualizations import ProgressVisualizer

DATA_FILE = ROOT / "demo_data" / "csv_results" / "gesture_data_team47.csv"
RESULTS_DIR = ROOT / "training_results"
SEED = 47
EPOCHS = 600

# Kept intentionally small: 123 samples / 1680 raw features is a heavily
# overparameterized regime for the previous 128->64 network, so the search
# only covers architectures small enough to plausibly generalize here.
HIDDEN_SIZE_OPTIONS = [(32, 16), (64, 32), (96, 48)]
WEIGHT_DECAY_OPTIONS = [0.0, 1e-4]
OPTIMIZER_NAMES = ["VanillaGD", "MomentumGD", "Adam"]


def make_optimizer(name, weight_decay):
    if name == "VanillaGD":
        return VanillaGD(learning_rate=0.05, weight_decay=weight_decay)
    if name == "MomentumGD":
        return MomentumGD(learning_rate=0.05, momentum=0.9, weight_decay=weight_decay)
    if name == "Adam":
        return Adam(learning_rate=0.005, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def build_grid():
    configs = []
    for hidden_sizes in HIDDEN_SIZE_OPTIONS:
        for optimizer_name in OPTIMIZER_NAMES:
            for weight_decay in WEIGHT_DECAY_OPTIONS:
                hidden_tag = "-".join(str(size) for size in hidden_sizes)
                configs.append({
                    "name": f"{optimizer_name}_h{hidden_tag}_wd{weight_decay}",
                    "hidden_sizes": hidden_sizes,
                    "optimizer_name": optimizer_name,
                    "weight_decay": weight_decay,
                })
    return configs


def augment_minority_classes(X, y, rng, noise_scale=0.08, cap_multiplier=3):
    """Jitter-duplicate minority classes for the training split only.

    The raw class counts (idle=64, swipe_left=22, swipe_right=23, rotate=14)
    are imbalanced enough - especially the 14-sample 'rotate' class, which
    also needs the strictest confidence threshold at inference time - that
    without this the network mostly just learns to predict 'idle'. Gaussian
    jitter is applied in the already-standardized feature space produced by
    preprocess.py, so a small scale (0.08) is a modest, class-preserving
    perturbation rather than a distortion.
    """
    class_counts = {class_id: int(np.sum(y == class_id)) for class_id in np.unique(y)}
    majority_count = max(class_counts.values())

    X_parts, y_parts = [X], [y]
    for class_id, count in class_counts.items():
        target = min(majority_count, count * cap_multiplier)
        extra_needed = target - count
        if extra_needed <= 0:
            continue
        class_rows = X[y == class_id]
        picks = rng.integers(0, len(class_rows), size=extra_needed)
        noise = rng.normal(scale=noise_scale, size=(extra_needed, X.shape[1]))
        X_parts.append(class_rows[picks] + noise)
        y_parts.append(np.full(extra_needed, class_id))

    return np.concatenate(X_parts), np.concatenate(y_parts)


def _snapshot_weights(model):
    return [(layer.weights.copy(), layer.biases.copy())
            for layer in model.layers if isinstance(layer, LinearLayer)]


def _restore_weights(model, snapshot):
    index = 0
    for layer in model.layers:
        if isinstance(layer, LinearLayer):
            layer.weights, layer.biases = snapshot[index]
            index += 1


def _validation_view(history):
    """Rename val_* keys to the plain keys ProgressVisualizer expects, so the
    saved/plotted curve reflects held-out generalization, not training-set
    performance (the previous version plotted training-set metrics only)."""
    return {
        "loss": history["val_loss"],
        "accuracy": history["val_accuracy"],
        "f1_score": history["val_f1_score"],
    }


def train_config(config, X_train, y_train, X_val, y_val, epochs=EPOCHS, seed=SEED):
    np.random.seed(seed)  # identical initialization makes configs comparable
    # feature_count from the actual loaded data, not model_config's default -
    # otherwise a change to preprocess.py's output width would silently build
    # a mismatched first layer instead of erroring loudly.
    model = build_model(config["hidden_sizes"], feature_count=X_train.shape[1])
    optimizer = make_optimizer(config["optimizer_name"], config["weight_decay"])
    loss_function = CrossEntropySoftmax()

    history = {
        "loss": [], "accuracy": [], "f1_score": [],
        "val_loss": [], "val_accuracy": [], "val_f1_score": [],
    }

    best_val_loss = np.inf
    best_epoch = 0
    best_snapshot = _snapshot_weights(model)

    for epoch in range(epochs):
        train_probabilities = loss_function.forward(model.forward(X_train))
        train_loss = loss_function.calculate_loss(y_train)
        model.backward(loss_function.backward(y_train))

        if isinstance(optimizer, Adam):
            optimizer.begin_step()
        for layer in model.layers:
            if isinstance(layer, LinearLayer):
                optimizer.update_layer(layer)

        train_predictions = np.argmax(train_probabilities, axis=1)
        history["loss"].append(float(train_loss))
        history["accuracy"].append(float(np.mean(train_predictions == y_train)))
        history["f1_score"].append(macro_f1(y_train, train_predictions))

        val_probabilities = loss_function.forward(model.forward(X_val))
        val_loss = loss_function.calculate_loss(y_val)
        val_predictions = np.argmax(val_probabilities, axis=1)
        history["val_loss"].append(float(val_loss))
        history["val_accuracy"].append(float(np.mean(val_predictions == y_val)))
        history["val_f1_score"].append(macro_f1(y_val, val_predictions))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_snapshot = _snapshot_weights(model)

    _restore_weights(model, best_snapshot)
    return model, history, best_epoch


def main():
    print("========================================")
    print("  TRAINING THE FINAL MODEL")
    print("  (stratified train/val split + hyperparameter search)")
    print("========================================\n")

    dataframe = pd.read_csv(DATA_FILE, header=None)
    X = dataframe.iloc[:, :-1].to_numpy(dtype=float)
    y = dataframe.iloc[:, -1].to_numpy(dtype=int)
    print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features.")

    X_train, X_val, y_train, y_val = stratified_split(X, y, validation_ratio=0.2, seed=SEED)
    print(f"Stratified split: {len(y_train)} train / {len(y_val)} validation "
          "(validation is held out from all training and hyperparameter selection).")

    rng = np.random.default_rng(SEED)
    X_train_aug, y_train_aug = augment_minority_classes(X_train, y_train, rng)
    print(f"After jitter-augmenting minority classes: {len(y_train_aug)} training samples "
          "(validation set is never augmented).\n")

    configs = build_grid()
    print(f"Searching {len(configs)} hyperparameter configurations "
          f"({len(HIDDEN_SIZE_OPTIONS)} architectures x {len(OPTIMIZER_NAMES)} optimizers "
          f"x {len(WEIGHT_DECAY_OPTIONS)} weight-decay settings)...\n")

    results = []
    for config in configs:
        model, history, best_epoch = train_config(config, X_train_aug, y_train_aug, X_val, y_val)
        results.append({
            **config,
            "model": model,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": history["val_loss"][best_epoch],
            "best_val_accuracy": history["val_accuracy"][best_epoch],
            "best_val_f1": history["val_f1_score"][best_epoch],
        })
        print(f"  {config['name']:<26s} best epoch {best_epoch:4d}  "
              f"val_loss={results[-1]['best_val_loss']:.4f}  "
              f"val_acc={results[-1]['best_val_accuracy']:.3f}  "
              f"val_f1={results[-1]['best_val_f1']:.3f}")

    results.sort(key=lambda r: (-r["best_val_f1"], r["best_val_loss"]))
    winner = results[0]

    print(f"\nBest configuration: {winner['name']}")
    print(f"  hidden_sizes={winner['hidden_sizes']}  optimizer={winner['optimizer_name']}  "
          f"weight_decay={winner['weight_decay']}")
    print(f"  validation accuracy={winner['best_val_accuracy']:.3f}  "
          f"macro-F1={winner['best_val_f1']:.3f}  (best epoch {winner['best_epoch']})")

    RESULTS_DIR.mkdir(exist_ok=True)

    # Full search log (evidence for M7's hyperparameter-optimization requirement).
    summary = pd.DataFrame([{
        "name": r["name"],
        "hidden_sizes": r["hidden_sizes"],
        "optimizer": r["optimizer_name"],
        "weight_decay": r["weight_decay"],
        "best_epoch": r["best_epoch"],
        "val_loss": r["best_val_loss"],
        "val_accuracy": r["best_val_accuracy"],
        "val_f1": r["best_val_f1"],
    } for r in results])
    summary.to_csv(RESULTS_DIR / "hyperparameter_search_results.csv", index=False)
    print(f"\nFull search log saved to {RESULTS_DIR / 'hyperparameter_search_results.csv'}")

    # Comparison plot across the top 5 configs (validation curves). Saves each
    # config's history to its own file and reloads it before plotting - O1.1
    # asks for the ability to load saved data from multiple models to build a
    # combined visualization, not just compare histories already in memory.
    top_results = results[:5]
    comparison = {}
    for r in top_results:
        history_path = RESULTS_DIR / f"comparison_{r['name']}"
        ProgressVisualizer.save_training_history(_validation_view(r["history"]), str(history_path))
        comparison[r["name"]] = ProgressVisualizer.load_training_history(str(history_path))
    ProgressVisualizer.compare_multiple_models(comparison)

    # Winner's full validation learning curve + raw data.
    winner_val_history = _validation_view(winner["history"])
    ProgressVisualizer.save_training_history(
        winner["history"], str(RESULTS_DIR / "winner_full_history")
    )
    ProgressVisualizer.plot_single_model_metrics(winner_val_history)

    # Confusion matrix on the held-out validation set (previously computed on
    # training data, which is misleadingly optimistic).
    winner_model = winner["model"]
    val_probabilities = CrossEntropySoftmax().forward(winner_model.forward(X_val))
    val_predictions = np.argmax(val_probabilities, axis=1)
    classes = [CLASS_TO_EVENT[i] for i in range(len(CLASS_TO_EVENT))]
    ProgressVisualizer.plot_confusion_matrix(y_val, val_predictions, classes)

    winner_model.save_weights(str(WEIGHTS_PATH))
    print(f"\nSaved final model weights to {WEIGHTS_PATH}.npz")


if __name__ == "__main__":
    main()
