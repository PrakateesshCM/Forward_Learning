import numpy as np
from .layers import FBERLayer


class FBERNetwork:
    """Stack of FBER layers plus a closed-form ridge readout.

    layer_sizes = [input_dim, h1, h2, ...]; the last entry is the width fed to the readout.
    """

    def __init__(self, layer_sizes, num_classes, num_experts=3, lam=1e-2,
                 routing_gamma=10.0, seed=0):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least [input_dim, hidden_dim].")
        self.layer_sizes = layer_sizes
        self.num_classes = num_classes
        self.K = num_experts
        self.lam = lam
        self.gamma = routing_gamma
        self.seed = seed
        self.layers = []
        self.W_out = None

    @staticmethod
    def _aug(A):
        return np.hstack([A, np.ones((A.shape[0], 1))])

    def fit(self, X, Y):
        if Y.shape[1] != self.num_classes:
            raise ValueError(f"Y has {Y.shape[1]} columns but num_classes={self.num_classes}.")
        self.layers = []  # refitting must not stack old layers
        A = X.copy()
        for i in range(len(self.layer_sizes) - 1):
            layer = FBERLayer(self.layer_sizes[i], self.layer_sizes[i + 1],
                              num_experts=self.K, lam=self.lam,
                              routing_gamma=self.gamma, seed=self.seed + i)
            layer.fit(A, Y)
            self.layers.append(layer)
            A = layer.forward(A)

        A_aug = self._aug(A)
        G = A_aug.T @ A_aug + self.lam * np.eye(A_aug.shape[1])
        self.W_out = np.linalg.solve(G, A_aug.T @ Y)
        return self

    def _scores(self, X):
        A = X.copy()
        for layer in self.layers:
            A = layer.forward(A)
        return self._aug(A) @ self.W_out

    def predict(self, X):
        return np.argmax(self._scores(X), axis=1)
