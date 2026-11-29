import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from sklearn.datasets import make_classification
from fber.network import FBERNetwork
from fber.utils import load_and_preprocess
from fber.analysis import binding_crosstalk


def _data():
    X, y = make_classification(n_samples=200, n_features=10, n_informative=6,
                               n_classes=3, random_state=42)
    return load_and_preprocess(X, y)


def test_network_shapes_and_learning():
    X_train, X_test, y_train, y_test, Y_train, Y_test = _data()
    model = FBERNetwork([10, 16], num_classes=3, num_experts=2, seed=0)
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape
    assert len(np.unique(preds)) > 1
    assert np.mean(preds == y_test) > 1 / 3  # better than chance


def test_deterministic_given_seed():
    X_train, X_test, _, _, Y_train, _ = _data()
    p1 = FBERNetwork([10, 16], 3, num_experts=2, seed=7).fit(X_train, Y_train).predict(X_test)
    p2 = FBERNetwork([10, 16], 3, num_experts=2, seed=7).fit(X_train, Y_train).predict(X_test)
    assert np.array_equal(p1, p2)


def test_refit_does_not_stack_layers():
    X_train, _, _, _, Y_train, _ = _data()
    model = FBERNetwork([10, 16, 16], 3, num_experts=2, seed=0)
    model.fit(X_train, Y_train)
    model.fit(X_train, Y_train)
    assert len(model.layers) == 2


def test_single_expert_works():
    X_train, X_test, _, y_test, Y_train, _ = _data()
    model = FBERNetwork([10, 16], 3, num_experts=1, seed=0).fit(X_train, Y_train)
    assert model.predict(X_test).shape == y_test.shape


def test_binding_crosstalk_small_but_nonzero():
    c = binding_crosstalk(m=64, n_classes=10, seed=0)
    assert 0.0 < c < 0.5  # quasi-orthogonal, NOT exactly zero


if __name__ == "__main__":
    test_network_shapes_and_learning()
    test_deterministic_given_seed()
    test_refit_does_not_stack_layers()
    test_single_expert_works()
    test_binding_crosstalk_small_but_nonzero()
    print("All tests passed.")
