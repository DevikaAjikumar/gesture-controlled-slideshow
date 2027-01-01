import numpy as np
from ss26_gesture_ml_core.layers import LinearLayer, ReLULayer
from ss26_gesture_ml_core.losses import CrossEntropySoftmax
from ss26_gesture_ml_core.optimizers import VanillaGD
from ss26_gesture_ml_core.models import NeuralNetwork
from ss26_gesture_ml_core.visualizations import ProgressVisualizer


def macro_f1(y_true, y_pred, class_count):
    """Macro-averaged F1: the unweighted mean of the per-class F1 scores."""
    scores = []
    for class_id in range(class_count):
        true_positive = np.sum((y_true == class_id) & (y_pred == class_id))
        false_positive = np.sum((y_true != class_id) & (y_pred == class_id))
        false_negative = np.sum((y_true == class_id) & (y_pred != class_id))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))

# Quick end-to-end demo of the framework on a synthetic classification
# problem, so we don't have to run the real (much slower) gesture pipeline
# just to check the pieces still fit together. Also exercises everything
# O1.1 requires so we get the plots for free.

# 1. synthetic data: 300 samples, 2 features, 3 classes split by quadrant
print("Generating synthetic training data...")
X = np.random.randn(300, 2)
y = np.array([0 if x[0] > 0 and x[1] > 0 else 1 if x[0] < 0 and x[1] > 0 else 2 for x in X])

# 2. build a small network (O1)
print("Assembling the Neural Network...")
layers = [
    LinearLayer(n_inputs=2, n_neurons=16),
    ReLULayer(),
    LinearLayer(n_inputs=16, n_neurons=3)  # 3 outputs, one per class
]

loss_function = CrossEntropySoftmax()
optimizer = VanillaGD(learning_rate=0.05)
model = NeuralNetwork(layers)

# 3. train
print("Starting training loop...")
epochs = 200
history = {'loss': [], 'accuracy': [], 'f1_score': []}

for epoch in range(epochs):
    raw_outputs = model.forward(X)
    probabilities = loss_function.forward(raw_outputs)
    loss = loss_function.calculate_loss(y)

    dvalues = loss_function.backward(y)
    model.backward(dvalues)

    for layer in model.layers:
        if isinstance(layer, LinearLayer):
            optimizer.update_layer(layer)

    predictions = np.argmax(probabilities, axis=1)
    accuracy = np.mean(predictions == y)
    f1_score = macro_f1(y, predictions, class_count=3)

    history['loss'].append(loss)
    history['accuracy'].append(accuracy)
    history['f1_score'].append(f1_score)

print(f"Training complete. Final loss: {loss:.4f}, final accuracy: {accuracy:.4f}")

# 4. O1.1 visualizations
print("\nGenerating O1.1 visualizations...")

ProgressVisualizer.save_training_history(history, "demo_model_run")
ProgressVisualizer.plot_single_model_metrics(history)

classes = ["Gesture 0", "Gesture 1", "Gesture 2"]
ProgressVisualizer.plot_confusion_matrix(y, predictions, classes)

# fake a second, worse run just to demonstrate the multi-model comparison plot
bad_history = {
    'loss': [l * 1.5 for l in history['loss']],
    'accuracy': [a * 0.7 for a in history['accuracy']],
    'f1_score': [f * 0.7 for f in history['f1_score']]
}

models_to_compare = {
    "Model A (LR=0.05)": history,
    "Model B (LR=0.01)": bad_history
}
ProgressVisualizer.compare_multiple_models(models_to_compare)
