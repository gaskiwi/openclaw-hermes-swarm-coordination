"""
Numpy GNN Policy: shared-weight MLP for Type A and Type B bots.
"""
import numpy as np


class GNNPolicy:
    def __init__(self, obs_dim: int = 20, hidden_dim: int = 32,
                 action_dim_a: int = 2, action_dim_b: int = 2, seed: int = 0):
        rng = np.random.RandomState(seed)
        scale = 0.1

        # Type A
        self.w_a1 = rng.randn(obs_dim, hidden_dim) * scale
        self.b_a1 = np.zeros(hidden_dim)
        self.w_a2 = rng.randn(hidden_dim, action_dim_a) * scale
        self.b_a2 = np.zeros(action_dim_a)

        # Type B
        self.w_b1 = rng.randn(obs_dim, hidden_dim) * scale
        self.b_b1 = np.zeros(hidden_dim)
        self.w_b2 = rng.randn(hidden_dim, action_dim_b) * scale
        self.b_b2 = np.zeros(action_dim_b)

    def forward_type_a(self, obs: np.ndarray) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        h = np.tanh(obs @ self.w_a1 + self.b_a1)
        out = np.tanh(h @ self.w_a2 + self.b_a2)
        return out[0] if single else out

    def forward_type_b(self, obs: np.ndarray) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        h = np.tanh(obs @ self.w_b1 + self.b_b1)
        out = np.tanh(h @ self.w_b2 + self.b_b2)
        return out[0] if single else out

    def get_weights(self) -> np.ndarray:
        return np.concatenate([
            self.w_a1.flatten(), self.b_a1, self.w_a2.flatten(), self.b_a2,
            self.w_b1.flatten(), self.b_b1, self.w_b2.flatten(), self.b_b2,
        ])

    def set_weights(self, w: np.ndarray) -> None:
        dims = [
            (20*32, (20,32)), (32, (32,)), (32*2, (32,2)), (2, (2,)),
            (20*32, (20,32)), (32, (32,)), (32*2, (32,2)), (2, (2,)),
        ]
        names = ['w_a1','b_a1','w_a2','b_a2','w_b1','b_b1','w_b2','b_b2']
        idx = 0
        for (sz, shape), name in zip(dims, names):
            arr = w[idx:idx+sz].reshape(shape)
            setattr(self, name, arr)
            idx += sz

    def save(self, path: str) -> None:
        np.save(path, self.get_weights())

    def load(self, path: str) -> None:
        self.set_weights(np.load(path))
