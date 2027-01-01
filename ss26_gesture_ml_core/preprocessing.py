"""Reusable preprocessing components for the Team 47 NumPy ML framework."""

import numpy as np


class PCA:
    """Principal component analysis implemented only with NumPy.

    ``n_components`` may be an integer or a variance ratio in ``(0, 1]``.
    The class learns exclusively from the training set; validation and test data
    must only be passed to :meth:`transform` to avoid data leakage.
    """

    def __init__(self, n_components=0.95):
        if not (isinstance(n_components, int) or 0 < n_components <= 1):
            raise ValueError("n_components must be a positive integer or a ratio in (0, 1].")
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("PCA expects a 2D array with at least two samples.")

        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
        explained_variance = (singular_values ** 2) / (X.shape[0] - 1)
        total_variance = explained_variance.sum()
        ratios = (explained_variance / total_variance
                  if total_variance > 0 else np.zeros_like(explained_variance))

        if isinstance(self.n_components, int):
            component_count = min(self.n_components, right_vectors.shape[0])
        else:
            component_count = int(np.searchsorted(np.cumsum(ratios), self.n_components) + 1)

        self.components_ = right_vectors[:component_count]
        self.explained_variance_ = explained_variance[:component_count]
        self.explained_variance_ratio_ = ratios[:component_count]
        self.n_components_ = component_count
        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fitted before transform is called.")
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_reduced):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fitted before inverse_transform is called.")
        return np.asarray(X_reduced, dtype=float) @ self.components_ + self.mean_
