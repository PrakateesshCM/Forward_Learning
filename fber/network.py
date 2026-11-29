import numpy as np
from .layers import FBERLayer

class FBERNetwork:
    def __init__(self, layer_sizes, num_classes, num_experts=3, lam=1e-2):
        self.layer_sizes = layer_sizes
        self.num_classes = num_classes
        self.K = num_experts
        self.lam = lam
        self.layers = []
        self.W_out = None
        
    def fit(self, X, Y):
        A = X.copy()
        for i in range(len(self.layer_sizes) - 1):
            m_in = self.layer_sizes[i]
            m_out = self.layer_sizes[i+1]
            
            layer = FBERLayer(m_in, m_out, num_experts=self.K, lam=self.lam)
            layer.fit(A, Y)
            self.layers.append(layer)
            A = layer.forward(A)
            
        m_out = self.layer_sizes[-1]
        self.W_out = np.linalg.inv(A.T @ A + self.lam * np.eye(m_out)) @ A.T @ Y

    def predict(self, X):
        A = X.copy()
        for layer in self.layers:
            A = layer.forward(A)
        logits = A @ self.W_out
        return np.argmax(logits, axis=1)