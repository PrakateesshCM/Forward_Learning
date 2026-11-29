import time
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


def _scale_and_encode(splits):
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    encoder = OneHotEncoder(sparse_output=False)
    Y_train = encoder.fit_transform(y_train.reshape(-1, 1))
    Y_val = encoder.transform(y_val.reshape(-1, 1))
    Y_test = encoder.transform(y_test.reshape(-1, 1))
    return X_train, X_val, X_test, y_train, y_val, y_test, Y_train, Y_val, Y_test


def get_splits(X, y, seed=42):
    """Stratified Train (60%) / Validation (20%) / Test (20%) split.

    Scaler is fit on train only. Returns
    X_train, X_val, X_test, y_train, y_val, y_test, Y_train, Y_val, Y_test.
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=seed, stratify=y_temp)
    return _scale_and_encode((X_train, X_val, X_test, y_train, y_val, y_test))


def load_and_preprocess(X, y, seed=42):
    """Stratified 80/20 train/test split with scaling and one-hot labels.

    Returns X_train, X_test, y_train, y_test, Y_train, Y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    encoder = OneHotEncoder(sparse_output=False)
    Y_train = encoder.fit_transform(y_train.reshape(-1, 1))
    Y_test = encoder.transform(y_test.reshape(-1, 1))
    return X_train, X_test, y_train, y_test, Y_train, Y_test


def evaluate_model(model, X_train, y_train, Y_train, X_test, y_test):
    """Fit on (X_train, Y_train); return (test accuracy, fit time in seconds)."""
    t0 = time.perf_counter()
    model.fit(X_train, Y_train)
    fit_time = time.perf_counter() - t0
    acc = float(np.mean(model.predict(X_test) == y_test))
    return acc, fit_time
