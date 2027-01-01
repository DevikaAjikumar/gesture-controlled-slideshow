import numpy as np
from .layers import LinearLayer

class NeuralNetwork:
    """Groups a list of layers together so we don't have to save/load weights
    layer by layer, and holds the prediction-mode method M3 needs."""
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, dvalues):
        for layer in reversed(self.layers):
            dvalues = layer.backward(dvalues)

    def predict(self, X, loss_function):
        """Inference mode for the live slideshow (M3) - no gradients, just a
        forward pass through softmax and the argmax of the result."""
        raw_outputs = self.forward(X)
        probabilities = loss_function.forward(raw_outputs)
        return np.argmax(probabilities, axis=1)

    def save_weights(self, filename):
        """Bundles every LinearLayer's weights/biases into one .npz file."""
        weights_data = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, LinearLayer):
                weights_data[f'w{i}'] = layer.weights
                weights_data[f'b{i}'] = layer.biases

        np.savez(filename, **weights_data)
        print(f"Weights successfully saved to {filename}.npz")

    def load_weights(self, filename):
        """Loads weights back into a network built with the same architecture."""
        data = np.load(filename + ".npz")
        for i, layer in enumerate(self.layers):
            if isinstance(layer, LinearLayer):
                layer.weights = data[f'w{i}']
                layer.biases = data[f'b{i}']

        print(f"Weights successfully loaded from {filename}.npz")
