import numpy as np
from scipy.fft import rfft, irfft
from sklearn.cluster import KMeans

class FBERLayer:
    def __init__(self, m_in, m_out, num_experts=3, lam=1e-3, routing_gamma=10.0):
        self.m_in = m_in
        self.m_out = m_out
        self.K = num_experts
        self.lam = lam
        self.gamma = routing_gamma
        self.Q = np.random.randn(m_in, m_out) / np.sqrt(m_in)
        self.U = None 
        self.kmeans = None
        self.W_experts = []

    def _generate_targets(self, A, Y):
        A_proj = np.tanh(A @ self.Q)
        Y_proj = np.tanh(Y @ self.U)
        A_fft = rfft(A_proj, axis=1)
        Y_fft = rfft(Y_proj, axis=1)
        bound_fft = A_fft * Y_fft
        return irfft(bound_fft, n=self.m_out, axis=1)

    def _compute_routing(self, A):
        dists = self.kmeans.transform(A)
        logits = -self.gamma * dists
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def fit(self, A, Y):
        N, K_classes = Y.shape
        self.U = np.random.randn(K_classes, self.m_out) / np.sqrt(K_classes)
        Z_tilde = self._generate_targets(A, Y)
        
        self.kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=42)
        self.kmeans.fit(A)
        pi = self._compute_routing(A)
        
        self.W_experts = []
        for k in range(self.K):
            D_k = pi[:, k:k+1]
            A_weighted = A * D_k
            G = A.T @ A_weighted + self.lam * np.eye(self.m_in)
            C = A_weighted.T @ Z_tilde
            W_k = np.linalg.inv(G) @ C
            self.W_experts.append(W_k)

    def forward(self, A):
        pi = self._compute_routing(A)
        expert_outputs = np.zeros((A.shape[0], self.m_out))
        for k in range(self.K):
            Z_k = A @ self.W_experts[k]
            expert_outputs += pi[:, k:k+1] * Z_k
        return np.tanh(expert_outputs)