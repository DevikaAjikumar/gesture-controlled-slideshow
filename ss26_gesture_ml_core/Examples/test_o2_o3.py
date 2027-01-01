"""Small executable checks for the framework's O2 and O3 components."""

import numpy as np

from ss26_gesture_ml_core.layers import LinearLayer
from ss26_gesture_ml_core.optimizers import Adam, MomentumGD
from ss26_gesture_ml_core.preprocessing import PCA


def test_pca():
    rng = np.random.default_rng(47)
    base = rng.normal(size=(100, 2))
    X = np.column_stack([base, base[:, 0] + base[:, 1], base[:, 0] * 0.5])
    pca = PCA(0.95)
    reduced = pca.fit_transform(X)
    assert reduced.shape[0] == X.shape[0]
    assert reduced.shape[1] < X.shape[1]
    assert pca.explained_variance_ratio_.sum() >= 0.95


def test_optimizer(optimizer):
    layer = LinearLayer(2, 1)
    layer.inputs = np.ones((2, 2))
    before = layer.weights.copy()
    layer.dweights = np.ones_like(layer.weights)
    layer.dbiases = np.ones_like(layer.biases)
    if isinstance(optimizer, Adam):
        optimizer.begin_step()
    optimizer.update_layer(layer)
    assert not np.array_equal(before, layer.weights)


if __name__ == "__main__":
    test_pca()
    test_optimizer(MomentumGD())
    test_optimizer(Adam())
    print("O2/O3 framework checks passed.")
