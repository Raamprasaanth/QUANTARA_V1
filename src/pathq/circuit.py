"""
PathQ circuit: a pathway-entangled variational quantum classifier
=================================================================

qubit i  <->  cancer-hallmark pathway i   (angle-encoded pathway activity)
ZZ coupling only along the *biological crosstalk graph* (sparse, shallow,
hardware-friendly).  Read-out = <Z_i> (pathway state) and <Z_i Z_j> for every
coupled pair (pathway-interaction state).  A linear head maps them to a
disease probability, so every prediction decomposes into pathway and
pathway-interaction contributions  (built-in, exact explainability).

    |0>^n --RY(angle_i)-->  [ IsingZZ(gamma_l,e) on edges ; Rot(theta_l,i) ] x L
          --> <Z_i>, <Z_i Z_j>  --> w.f + b --> sigmoid
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class PathQClassifier:
    def __init__(
        self,
        edges,
        n_qubits: int = 8,
        n_layers: int = 2,
        lr: float = 0.08,
        epochs: int = 80,
        l2: float = 1e-2,
        batch_size: int | None = None,
        seed: int = 0,
    ):
        self.edges = [tuple(e) for e in edges]
        self.n = n_qubits
        self.L = n_layers
        self.E = len(self.edges)
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.batch_size, self.seed = batch_size, seed
        self.n_feat = self.n + self.E
        self._qnodes: dict = {}
        self.loss_history_: list[float] = []

    # ------------------------------------------------------------------ QNode
    def _get_qnode(self, mode: str = "exact", shots: int | None = None, noise_p: float = 0.0):
        key = (mode, shots, noise_p)
        if key in self._qnodes:
            return self._qnodes[key]
        n, L, edges = self.n, self.L, self.edges
        if noise_p > 0:
            dev = qml.device("default.mixed", wires=n)
            kwargs = dict(interface="autograd", diff_method="backprop")
        elif shots:
            dev = qml.device("default.qubit", wires=n, seed=self.seed)
            kwargs = dict(interface="autograd", diff_method=None)
        else:
            dev = qml.device("default.qubit", wires=n)
            kwargs = dict(interface="autograd", diff_method="backprop")

        def circuit(x, theta, gamma):
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            for layer in range(L):
                for k, (i, j) in enumerate(edges):
                    qml.IsingZZ(gamma[layer, k], wires=[i, j])
                for q in range(n):
                    qml.Rot(theta[layer, q, 0], theta[layer, q, 1], theta[layer, q, 2], wires=q)
                if noise_p > 0:
                    for q in range(n):
                        qml.DepolarizingChannel(noise_p, wires=q)
            obs = [qml.expval(qml.PauliZ(i)) for i in range(n)]
            obs += [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j)) for i, j in edges]
            return obs

        node = qml.QNode(circuit, dev, **kwargs)
        if noise_p == 0 and shots:
            node = qml.set_shots(node, shots=shots)  # current PennyLane API
        self._qnodes[key] = node
        return node

    # ------------------------------------------------------------- parameters
    def _unpack(self, p):
        a = self.L * self.n * 3
        b = a + self.L * self.E
        theta = p[:a].reshape(self.L, self.n, 3)
        gamma = p[a:b].reshape(self.L, self.E)
        w = p[b : b + self.n_feat]
        bias = p[b + self.n_feat]
        return theta, gamma, w, bias

    def _init_params(self, rng):
        theta = rng.normal(0, 0.4, self.L * self.n * 3)
        gamma = rng.normal(0, 0.4, self.L * self.E)
        w = np.zeros(self.n_feat)
        return np.concatenate([theta, gamma, w, [0.0]])

    # --------------------------------------------------------------- features
    def _features(self, A, p, **qkw):
        node = self._get_qnode(**qkw)
        theta, gamma, _, _ = self._unpack(p)
        out = node(A, theta, gamma)
        return pnp.stack(out, axis=1)

    def features(self, A, **qkw):
        A = np.atleast_2d(np.asarray(A, float))
        return np.asarray(self._features(pnp.array(A, requires_grad=False), self.params_, **qkw))

    # ----------------------------------------------------------------- cost
    def _cost(self, p, A, y):
        f = self._features(A, p)
        _, _, w, b = self._unpack(p)
        z = f @ w + b
        bce = pnp.mean(pnp.maximum(z, 0) - y * z + pnp.log(1 + pnp.exp(-pnp.abs(z))))
        return bce + self.l2 * pnp.sum(w**2)

    # ------------------------------------------------------------------ fit
    def fit(self, A, y):
        rng = np.random.default_rng(self.seed)
        A = pnp.array(np.asarray(A, float), requires_grad=False)
        y = pnp.array(np.asarray(y, float), requires_grad=False)
        p = pnp.array(self._init_params(rng), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=self.lr)
        N = len(y)
        self.loss_history_ = []
        for _ in range(self.epochs):
            if self.batch_size and self.batch_size < N:
                idx = rng.choice(N, self.batch_size, replace=False)
                Ab, yb = A[idx], y[idx]
            else:
                Ab, yb = A, y
            p, cost = opt.step_and_cost(lambda q: self._cost(q, Ab, yb), p)
            self.loss_history_.append(float(cost))
        self.params_ = pnp.array(p, requires_grad=False)
        self.train_features_ = self.features(np.asarray(A))
        self.train_angle_median_ = np.median(np.asarray(A), axis=0)
        return self

    # -------------------------------------------------------------- inference
    def decision_function(self, A, **qkw):
        f = self.features(A, **qkw)
        _, _, w, b = self._unpack(np.asarray(self.params_))
        return f @ np.asarray(w) + float(b)

    def predict_proba(self, A, **qkw):
        return _sigmoid(self.decision_function(A, **qkw))

    def predict(self, A, **qkw):
        return (self.predict_proba(A, **qkw) >= 0.5).astype(int)

    @classmethod
    def from_params(cls, edges, params, A_train, n_qubits: int = 8, n_layers: int = 2):
        """Rebuild a trained model from saved parameters (no re-training)."""
        m = cls(edges, n_qubits=n_qubits, n_layers=n_layers)
        m.params_ = pnp.array(np.asarray(params, float), requires_grad=False)
        A_train = np.asarray(A_train, float)
        m.train_features_ = m.features(A_train)
        m.train_angle_median_ = np.median(A_train, axis=0)
        return m

    # ---------------------------------------------------------- explainability
    def feature_names(self, qubit_names):
        return list(qubit_names) + [f"{qubit_names[i]}~{qubit_names[j]}" for i, j in self.edges]

    def explain(self, A):
        """Exact additive decomposition of the logit.

        contribution_k = w_k * (f_k - mean_train f_k)  for every pathway
        feature <Z_i> and every pathway-interaction feature <Z_i Z_j>.
        Also returns occlusion attributions: change of logit when a pathway's
        input is replaced by its training median (a non-additive check).
        """
        A = np.atleast_2d(np.asarray(A, float))
        f = self.features(A)
        _, _, w, b = self._unpack(np.asarray(self.params_))
        w = np.asarray(w)
        contrib = (f - self.train_features_.mean(axis=0)) * w
        base_logit = f @ w + float(b)
        occl = np.zeros((len(A), self.n))
        for q in range(self.n):
            A2 = A.copy()
            A2[:, q] = self.train_angle_median_[q]
            occl[:, q] = base_logit - self.decision_function(A2)
        return {"features": f, "contributions": contrib, "occlusion": occl, "logit": base_logit}
