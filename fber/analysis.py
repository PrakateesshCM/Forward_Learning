import numpy as np
from scipy.fft import rfft, irfft


def binding_crosstalk(m=64, n_classes=10, n_samples=500, seed=0):
    """Empirically measure crosstalk of circular-convolution binding.

    For random feature vectors p and random class vectors u_c (as in FBERLayer),
    computes the mean |cosine| between p (*) u_c and p (*) u_c' for c != c'.
    Zero would mean perfectly orthogonal bindings; random vectors give roughly
    1/sqrt(m), i.e. small but not zero.
    """
    rng = np.random.default_rng(seed)
    P = np.tanh(rng.standard_normal((n_samples, m)))
    U = np.tanh(rng.standard_normal((n_classes, m)) / np.sqrt(n_classes))
    P_fft = rfft(P, axis=1)
    bound = [irfft(P_fft * rfft(U[c])[None, :], n=m, axis=1) for c in range(n_classes)]

    cos_vals = []
    for c in range(n_classes):
        for d in range(c + 1, n_classes):
            num = np.sum(bound[c] * bound[d], axis=1)
            den = np.linalg.norm(bound[c], axis=1) * np.linalg.norm(bound[d], axis=1)
            cos_vals.append(np.abs(num / den))
    return float(np.mean(cos_vals))
