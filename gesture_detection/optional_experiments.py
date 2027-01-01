"""O2/O3 experiments: PCA and optimizer comparisons on gesture data.

This script is intentionally separate from ``train_final_model.py`` so running
the optional experiments cannot overwrite the production M3/M6 model weights.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEAM_ROOT = ROOT.parent
sys.path.insert(0, str(TEAM_ROOT))

from ss26_gesture_ml_core.layers import LinearLayer, ReLULayer
from ss26_gesture_ml_core.losses import CrossEntropySoftmax
from ss26_gesture_ml_core.models import NeuralNetwork
from ss26_gesture_ml_core.optimizers import Adam, MomentumGD, VanillaGD
from ss26_gesture_ml_core.preprocessing import PCA

from model_config import macro_f1, stratified_split as _stratified_split

DATA_FILE = ROOT / "demo_data" / "csv_results" / "gesture_data_team47.csv"
RESULTS_DIR = ROOT / "optional_results"
SEED = 47
EPOCHS = 200


def stratified_split(X, y, validation_ratio=0.2):
    return _stratified_split(X, y, validation_ratio=validation_ratio, seed=SEED)


def build_model(input_size):
    return NeuralNetwork([
        LinearLayer(input_size, 64),
        ReLULayer(),
        LinearLayer(64, 32),
        ReLULayer(),
        LinearLayer(32, 4),
    ])


def train_variant(name, optimizer, X_train, y_train, X_validation, y_validation):
    np.random.seed(SEED)  # identical initialization makes optimizer comparison fair
    model = build_model(X_train.shape[1])
    loss_function = CrossEntropySoftmax()
    history = {"loss": [], "accuracy": [], "f1_score": []}

    for _ in range(EPOCHS):
        loss_function.forward(model.forward(X_train))
        model.backward(loss_function.backward(y_train))
        if isinstance(optimizer, Adam):
            optimizer.begin_step()
        for layer in model.layers:
            if isinstance(layer, LinearLayer):
                optimizer.update_layer(layer)

        probabilities = loss_function.forward(model.forward(X_validation))
        loss = loss_function.calculate_loss(y_validation)
        predictions = np.argmax(probabilities, axis=1)
        history["loss"].append(float(loss))
        history["accuracy"].append(float(np.mean(predictions == y_validation)))
        history["f1_score"].append(macro_f1(y_validation, predictions))

    print(
        f"{name}: validation accuracy={history['accuracy'][-1]:.3f}, "
        f"macro-F1={history['f1_score'][-1]:.3f}"
    )
    return history


def save_results(histories, pca, original_feature_count):
    RESULTS_DIR.mkdir(exist_ok=True)
    raw = {
        "pca_original_features": np.array([original_feature_count]),
        "pca_components": np.array([pca.n_components_]),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
    }
    for model_name, history in histories.items():
        key = model_name.lower().replace(" ", "_")
        for metric, values in history.items():
            raw[f"{key}_{metric}"] = np.asarray(values)
    np.savez(RESULTS_DIR / "o2_o3_raw_results.npz", **raw)

    epochs = np.arange(EPOCHS)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, history in histories.items():
        axes[0].plot(epochs, history["loss"], label=name)
        axes[1].plot(epochs, history["accuracy"], label=name)
        axes[2].plot(epochs, history["f1_score"], label=name)
    for axis, title in zip(axes, ["Validation loss", "Validation accuracy", "Validation macro-F1"]):
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "o3_optimizer_comparison.png", dpi=160)
    plt.close(figure)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(7, 4.5))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative)
    plt.axhline(0.95, color="red", linestyle="--", label="95% target")
    plt.xlabel("Principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("O2 PCA explained variance")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "o2_pca_explained_variance.png", dpi=160)
    plt.close()


def main():
    dataframe = pd.read_csv(DATA_FILE, header=None)
    X = dataframe.iloc[:, :-1].to_numpy(dtype=float)
    y = dataframe.iloc[:, -1].to_numpy(dtype=int)
    X_train, X_validation, y_train, y_validation = stratified_split(X, y)

    # Fit PCA on training data only. This prevents validation-data leakage.
    pca = PCA(n_components=0.95)
    X_train_reduced = pca.fit_transform(X_train)
    X_validation_reduced = pca.transform(X_validation)
    print(
        f"O2 PCA: {X.shape[1]} -> {pca.n_components_} features; "
        f"retained variance={pca.explained_variance_ratio_.sum():.3f}"
    )

    variants = {
        "Vanilla GD": VanillaGD(learning_rate=0.01),
        "Momentum GD": MomentumGD(learning_rate=0.01, momentum=0.9),
        "Adam": Adam(learning_rate=0.001),
    }
    histories = {
        name: train_variant(
            name, optimizer, X_train_reduced, y_train,
            X_validation_reduced, y_validation
        )
        for name, optimizer in variants.items()
    }
    save_results(histories, pca, X.shape[1])
    print(f"Saved O2/O3 evidence to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
