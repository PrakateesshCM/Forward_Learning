import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.datasets import load_iris
from fber.network import FBERNetwork
from fber.utils import load_and_preprocess, evaluate_model


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test, Y_train, Y_test = load_and_preprocess(X, y)

    layer_sizes = [X.shape[1], 32, 32]
    model = FBERNetwork(layer_sizes, num_classes=3, num_experts=3, lam=1e-2, seed=0)

    acc, t = evaluate_model(model, X_train, y_train, Y_train, X_test, y_test)

    print("Dataset: Iris")
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(f"Training Time: {t:.4f} seconds")


if __name__ == "__main__":
    main()
