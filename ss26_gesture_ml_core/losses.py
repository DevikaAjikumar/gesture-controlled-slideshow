import numpy as np

class MeanSquaredError:
    """Standard MSE loss - average squared difference between prediction and target."""
    def calculate(self, y_pred, y_true):
        return np.mean(np.power(y_true - y_pred, 2))

    def backward(self, y_pred, y_true):
        # derivative of (y_true - y_pred)^2 w.r.t. y_pred
        samples = y_pred.shape[0]
        self.dinputs = -2 * (y_true - y_pred) / samples
        return self.dinputs


class CrossEntropySoftmax:
    """Softmax + cross-entropy, used for the gesture classifier. Softmax turns
    the raw output into a probability distribution over the 4 classes, and
    cross-entropy penalizes confident-but-wrong predictions much more than
    small errors."""
    def forward(self, inputs):
        # subtract the row max before exponentiating - exp() of a large number
        # overflows to inf/NaN otherwise, and subtracting a constant per row
        # doesn't change the softmax result since it cancels out in the ratio
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return self.probabilities

    def calculate_loss(self, y_true):
        samples = len(self.probabilities)
        # clip away from exactly 0/1 so log() doesn't blow up
        y_pred_clipped = np.clip(self.probabilities, 1e-7, 1 - 1e-7)
        correct_confidences = y_pred_clipped[range(samples), y_true]
        return np.mean(-np.log(correct_confidences))

    def backward(self, y_true):
        # gradient of softmax+cross-entropy combined simplifies to
        # (predicted_probabilities - one_hot_true_labels) / batch_size
        samples = len(self.probabilities)
        self.dinputs = self.probabilities.copy()
        self.dinputs[range(samples), y_true] -= 1
        self.dinputs = self.dinputs / samples
        return self.dinputs
