import numpy as np
from scipy.fft import rfft, irfft
from sklearn.cluster import KMeans


class FBERLayer:
    """One closed-form FBER layer.

    Fit:
      1. Random fixed projections Q (inputs) and U (labels).
      2. Targets Z~ = circular_convolution(tanh(A Q), tanh(Y U)) computed via FFT.
      3. K-Means on A defines soft routing pi_k(a) = softmax_k(-gamma * ||a - mu_k||).
      4. Per-expert weighted ridge regression (solved with np.linalg.solve).
    Forward: h = tanh( sum_k pi_k(a) * [a, 1] W_k ).
    """

    def __init__(self, m_in, m_out, num_experts=3, lam=1e-3, routing_gamma=10.0, seed=0):
        self.m_in = m_in
        self.m_out = m_out
        self.K = num_experts
        self.lam = lam
        self.gamma = routing_gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.Q = self.rng.standard_normal((m_in, m_out)) / np.sqrt(m_in)
        self.U = None
        self.kmeans = None
        self.W_experts = []

    @staticmethod
    def _aug(A):
        """Append a constant-1 column (bias term)."""
        return np.hstack([A, np.ones((A.shape[0], 1))])

    def _generate_targets(self, A, Y):
        A_proj = np.tanh(A @ self.Q)
        Y_proj = np.tanh(Y @ self.U)
        A_fft = rfft(A_proj, axis=1)
        Y_fft = rfft(Y_proj, axis=1)
        return irfft(A_fft * Y_fft, n=self.m_out, axis=1)

    def _compute_routing(self, A):
        dists = self.kmeans.transform(A)
        logits = -self.gamma * dists
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def fit(self, A, Y):
        n_classes = Y.shape[1]
        self.U = self.rng.standard_normal((n_classes, self.m_out)) / np.sqrt(n_classes)
        Z_tilde = self._generate_targets(A, Y)

        self.kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=self.seed)
        self.kmeans.fit(A)
        pi = self._compute_routing(A)

        A_aug = self._aug(A)
        eye = np.eye(self.m_in + 1)
        self.W_experts = []
        for k in range(self.K):
            A_weighted = A_aug * pi[:, k:k + 1]
            G = A_aug.T @ A_weighted + self.lam * eye
            C = A_weighted.T @ Z_tilde
            self.W_experts.append(np.linalg.solve(G, C))
        return self

    def forward(self, A):
        pi = self._compute_routing(A)
        A_aug = self._aug(A)
        out = np.zeros((A.shape[0], self.m_out))
        for k in range(self.K):
            out += pi[:, k:k + 1] * (A_aug @ self.W_experts[k])
        return np.tanh(out)
