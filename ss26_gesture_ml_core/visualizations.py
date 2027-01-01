import os

import matplotlib

# Force a non-interactive backend for headless runs (e.g. train_final_model.py)
# unless something already picked one (Jupyter's "%matplotlib inline" sets
# MPLBACKEND before this import runs). Without this, plt.show() below can
# block forever waiting for a GUI window that never gets closed - whether
# that happens depends on which backend matplotlib auto-detects, so it's not
# safe to just leave unset.
if "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class ProgressVisualizer:
    """Handles the visualizations required for O1.1: plotting metrics, saving
    the raw data behind them, and comparing multiple trained models."""

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, classes, title="Gesture Confusion Matrix"):
        """Accuracy alone can be misleading - a model that always predicts
        'idle' could still score decently if idle is the majority class. The
        confusion matrix shows exactly where it's getting confused instead
        (e.g. mixing up rotate with a swipe)."""
        num_classes = len(classes)
        matrix = np.zeros((num_classes, num_classes), dtype=int)

        for t, p in zip(y_true, y_pred):
            matrix[t][p] += 1

        plt.figure(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes)

        plt.title(title)
        plt.ylabel('Actual Gesture')
        plt.xlabel('Predicted Gesture')

        plt.savefig("confusion_matrix.png")
        print("Confusion matrix saved as 'confusion_matrix.png'")
        plt.show()

    @staticmethod
    def save_training_history(history_dict, filename):
        """O1.1 requires saving the raw data behind the graphs, not just the
        images, so this stores loss/accuracy/F1 history without needing to
        retrain to regenerate a plot later."""
        np.savez(filename, **history_dict)
        print(f"Raw training history safely archived to {filename}.npz")

    @staticmethod
    def load_training_history(filename):
        data = np.load(filename + ".npz")
        return {key: data[key] for key in data.files}

    @staticmethod
    def plot_single_model_metrics(history_dict):
        """Loss/accuracy/F1 over training epochs for one model."""
        epochs = range(len(history_dict['loss']))

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

        ax1.plot(epochs, history_dict['loss'], color='red')
        ax1.set_title('Training Loss (Error)')
        ax1.set_xlabel('Epochs')

        ax2.plot(epochs, history_dict['accuracy'], color='blue')
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epochs')

        ax3.plot(epochs, history_dict['f1_score'], color='green')
        ax3.set_title('Training F1 Score')
        ax3.set_xlabel('Epochs')

        plt.tight_layout()
        plt.savefig("single_model_metrics.png")
        plt.show()

    @staticmethod
    def compare_multiple_models(models_dict):
        """Overlays several models' histories on the same axes, so it's easy
        to see which hyperparameters actually made a difference."""
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

        for model_name, history in models_dict.items():
            epochs = range(len(history['loss']))

            ax1.plot(epochs, history['loss'], label=model_name)
            ax2.plot(epochs, history['accuracy'], label=model_name)
            ax3.plot(epochs, history['f1_score'], label=model_name)

        ax1.set_title('Model Comparison: Loss')
        ax1.legend()

        ax2.set_title('Model Comparison: Accuracy')
        ax2.legend()

        ax3.set_title('Model Comparison: F1 Score')
        ax3.legend()

        plt.tight_layout()
        plt.savefig("model_comparison.png")
        plt.show()
