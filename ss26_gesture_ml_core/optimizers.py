import numpy as np

class VanillaGD:
    """Plain gradient descent - each step moves the weights a fixed fraction
    (learning_rate) in the direction that reduces the loss the fastest."""
    def __init__(self, learning_rate=0.01, weight_decay=0.0):
        self.learning_rate = learning_rate
        # weight_decay (L2 regularization) pulls weights toward zero a little
        # on every step, independent of the gradient. Defaults to 0.0 so
        # nothing changes for code that doesn't pass it.
        self.weight_decay = weight_decay

    def update_layer(self, layer):
        # '-=' because the gradient points uphill, and we want to go downhill
        layer.weights -= self.learning_rate * (layer.dweights + self.weight_decay * layer.weights)
        layer.biases -= self.learning_rate * layer.dbiases


class MomentumGD:
    """Gradient descent with exponentially accumulated momentum."""

    def __init__(self, learning_rate=0.01, momentum=0.9, weight_decay=0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay

    def update_layer(self, layer):
        if not hasattr(layer, "weight_velocity"):
            layer.weight_velocity = np.zeros_like(layer.weights)
            layer.bias_velocity = np.zeros_like(layer.biases)
        weight_gradient = layer.dweights + self.weight_decay * layer.weights
        layer.weight_velocity = (
            self.momentum * layer.weight_velocity
            - self.learning_rate * weight_gradient
        )
        layer.bias_velocity = (
            self.momentum * layer.bias_velocity
            - self.learning_rate * layer.dbiases
        )
        layer.weights += layer.weight_velocity
        layer.biases += layer.bias_velocity


class Adam:
    """Adam optimizer with first/second moments and bias correction."""

    def __init__(self, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8, weight_decay=0.0):
        self.learning_rate = learning_rate
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.iterations = 0

    def begin_step(self):
        """Call once per training step, before updating any layer."""
        self.iterations += 1

    def update_layer(self, layer):
        if self.iterations == 0:
            raise RuntimeError("Call begin_step() once before updating layers.")
        if not hasattr(layer, "weight_momentums"):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.bias_momentums = np.zeros_like(layer.biases)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.biases)

        weight_gradient = layer.dweights + self.weight_decay * layer.weights
        layer.weight_momentums = (
            self.beta_1 * layer.weight_momentums + (1 - self.beta_1) * weight_gradient
        )
        layer.bias_momentums = (
            self.beta_1 * layer.bias_momentums + (1 - self.beta_1) * layer.dbiases
        )
        layer.weight_cache = (
            self.beta_2 * layer.weight_cache + (1 - self.beta_2) * weight_gradient ** 2
        )
        layer.bias_cache = (
            self.beta_2 * layer.bias_cache + (1 - self.beta_2) * layer.dbiases ** 2
        )

        weight_momentum_corrected = layer.weight_momentums / (1 - self.beta_1 ** self.iterations)
        bias_momentum_corrected = layer.bias_momentums / (1 - self.beta_1 ** self.iterations)
        weight_cache_corrected = layer.weight_cache / (1 - self.beta_2 ** self.iterations)
        bias_cache_corrected = layer.bias_cache / (1 - self.beta_2 ** self.iterations)

        layer.weights -= self.learning_rate * weight_momentum_corrected / (
            np.sqrt(weight_cache_corrected) + self.epsilon
        )
        layer.biases -= self.learning_rate * bias_momentum_corrected / (
            np.sqrt(bias_cache_corrected) + self.epsilon
        )
