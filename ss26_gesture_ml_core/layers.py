import numpy as np

class LinearLayer:
    """Fully connected layer: every input connects to every neuron in this layer."""
    def __init__(self, n_inputs, n_neurons):
        # He initialization - scaling by sqrt(2/n_inputs) keeps activations from
        # shrinking to zero or blowing up as they pass through several layers,
        # which matters more once you're stacking ReLUs like we are here.
        self.weights = np.random.randn(n_inputs, n_neurons) * np.sqrt(2. / n_inputs)
        # biases start at 0, no real reason to do anything fancier here
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        # cache the inputs, backward() needs them to compute dweights
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases
        return self.output

    def backward(self, dvalues):
        # gradients w.r.t. this layer's own parameters
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        # gradient to pass back to the previous layer
        self.dinputs = np.dot(dvalues, self.weights.T)
        # note: weights are NOT updated here - O1 requires the optimizer to be
        # decoupled from the layer, so update_layer() lives on the optimizer instead
        return self.dinputs


class ReLULayer:
    """ReLU activation. Without a nonlinearity here the whole stack of linear
    layers would collapse into a single linear function, so this is what
    actually lets the network fit anything more complex than a straight line."""
    def __init__(self):
        self.mask = None

    def forward(self, inputs):
        self.mask = (inputs > 0)
        self.output = inputs * self.mask
        return self.output

    def backward(self, dvalues):
        # only the inputs that were positive on the forward pass get gradient -
        # anything that got zeroed out didn't contribute to the output, so it
        # shouldn't get blamed for the error either
        self.dinputs = dvalues * self.mask
        return self.dinputs
