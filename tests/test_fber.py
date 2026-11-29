import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from sklearn.datasets import make_classification
from fber.network import FBERNetwork
from fber.utils import load_and_preprocess

def test_network_shapes():
    X, y = make_classification(n_samples=100, n_features=10, n_classes=3, random_state=42)
    X_train, X_test, y_train, y_test, Y_train, Y_test = load_and_preprocess(X, y)
    
    layer_sizes = [10, 16]
    model = FBERNetwork(layer_sizes, num_classes=3, num_experts=2)
    
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    
    assert preds.shape == y_test.shape, "Predictions shape mismatch"
    assert len(np.unique(preds)) > 1, "Model is predicting only one class"
    print("Test passed: Network shapes and learning verified.")

if __name__ == "__main__":
    test_network_shapes()