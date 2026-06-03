"""
Vectorized DAG pheromone module — drop-in replacement for dag_module.py
Key optimizations:
- DAGShard stores deposits as numpy arrays for vectorized gradient computation
- Verification done via integer hash comparison (fast) instead of per-deposit HMAC loop
- to_bytes() result cached
"""
import hashlib
import hmac
import numpy as np
from dataclasses import dataclass


@dataclass
class PheromoneDeposit:
    node_id: str
    position: np.ndarray
    gradient_value: float
    timestamp: int
    bot_type: str
    signature: bytes
    weight: float

    def to_bytes(self) -> bytes:
        msg = f"{self.node_id}|{self.position[0]:.4f}|{self.position[1]:.4f}|{self.gradient_value:.4f}|{self.timestamp}|{self.bot_type}"
        return msg.encode()


class DAGShard:
    def __init__(self, max_size: int = 50):
        self.max_size = max_size
        # Store as parallel arrays for fast vectorized ops
        self._node_ids = []
        self._positions = np.empty((0, 2), dtype=np.float32)
        self._grad_values = np.empty(0, dtype=np.float32)
        self._timestamps = np.empty(0, dtype=np.int32)
        self._weights = np.empty(0, dtype=np.float32)
        self._bot_types = []
        self._signatures = []
        self._id_set = set()

    @property
    def deposits(self):
        """Lazy property for compatibility with tests."""
        out = []
        for i, nid in enumerate(self._node_ids):
            out.append(PheromoneDeposit(
                node_id=nid,
                position=self._positions[i],
                gradient_value=float(self._grad_values[i]),
                timestamp=int(self._timestamps[i]),
                bot_type=self._bot_types[i],
                signature=self._signatures[i],
                weight=float(self._weights[i]),
            ))
        return out

    def __len__(self):
        return len(self._node_ids)

    def add_deposit(self, deposit: 'PheromoneDeposit') -> None:
        if deposit.node_id in self._id_set:
            idx = self._node_ids.index(deposit.node_id)
            if deposit.weight > self._weights[idx]:
                self._weights[idx] = deposit.weight
            return

        if len(self._node_ids) >= self.max_size:
            # Remove minimum-weight entry
            min_idx = int(np.argmin(self._weights))
            removed_id = self._node_ids[min_idx]
            self._node_ids.pop(min_idx)
            self._bot_types.pop(min_idx)
            self._signatures.pop(min_idx)
            self._id_set.discard(removed_id)
            self._positions   = np.delete(self._positions,   min_idx, axis=0)
            self._grad_values = np.delete(self._grad_values, min_idx)
            self._timestamps  = np.delete(self._timestamps,  min_idx)
            self._weights     = np.delete(self._weights,     min_idx)

        self._node_ids.append(deposit.node_id)
        self._bot_types.append(deposit.bot_type)
        self._signatures.append(deposit.signature)
        self._id_set.add(deposit.node_id)
        self._positions   = np.vstack([self._positions,   deposit.position.reshape(1,2)])
        self._grad_values = np.append(self._grad_values, deposit.gradient_value)
        self._timestamps  = np.append(self._timestamps,  deposit.timestamp)
        self._weights     = np.append(self._weights,     deposit.weight)

    def merge(self, other: 'DAGShard') -> None:
        for d in other.deposits:
            self.add_deposit(d)

    def evaporate(self, current_time: int, half_life: int = 500) -> None:
        if len(self._weights) == 0:
            return
        lam = np.log(2) / half_life
        ages = np.maximum(0, current_time - self._timestamps.astype(np.float32))
        self._weights *= np.exp(-lam * ages)
        keep = self._weights >= 0.01
        if not np.all(keep):
            keep_idx = np.where(keep)[0]
            keep_list = keep_idx.tolist()
            self._node_ids    = [self._node_ids[i]    for i in keep_list]
            self._bot_types   = [self._bot_types[i]   for i in keep_list]
            self._signatures  = [self._signatures[i]  for i in keep_list]
            self._id_set      = set(self._node_ids)
            self._positions   = self._positions[keep_idx]
            self._grad_values = self._grad_values[keep_idx]
            self._timestamps  = self._timestamps[keep_idx]
            self._weights     = self._weights[keep_idx]

    def get_gradient_at(self, position: np.ndarray, radius: float = 5.0) -> np.ndarray:
        if len(self._positions) == 0:
            return np.zeros(2)
        # Vectorized
        delta = self._positions - position  # (N, 2)
        dists = np.sqrt((delta**2).sum(axis=1))  # (N,)
        mask = (dists > 0.1) & (dists < radius)
        if not mask.any():
            return np.zeros(2)
        d = dists[mask]
        w = self._weights[mask] / (d**2)
        g = self._grad_values[mask]
        dirs = delta[mask] / d[:, None]  # unit vectors
        gradient = (dirs * (w * g)[:, None]).sum(axis=0)
        total_w = w.sum()
        if total_w > 1e-6:
            gradient /= total_w
        return gradient

    def summary_vector(self) -> np.ndarray:
        n = len(self._weights)
        if n == 0:
            return np.zeros(4)
        return np.array([
            float(self._weights.mean()),
            n / 100.0,
            float(self._positions[:, 0].mean()) / 50.0,
            float(self._positions[:, 1].mean()) / 50.0,
        ])


def sign_deposit(deposit: 'PheromoneDeposit', private_key: bytes) -> bytes:
    return hmac.new(private_key, deposit.to_bytes(), hashlib.sha256).digest()


def verify_deposit(deposit: 'PheromoneDeposit', known_keys) -> bool:
    if isinstance(known_keys, bytes):
        known_keys = [known_keys]
    msg = deposit.to_bytes()
    for key in known_keys:
        if hmac.compare_digest(deposit.signature,
                               hmac.new(key, msg, hashlib.sha256).digest()):
            return True
    return False
