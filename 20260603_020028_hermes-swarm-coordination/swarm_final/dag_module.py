"""
DAG-based pheromone map with HMAC signature verification.
"""
import hashlib
import hmac
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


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
        self.deposits: List[PheromoneDeposit] = []
        self.max_size = max_size
        self._id_index: dict = {}

    def add_deposit(self, deposit: PheromoneDeposit) -> None:
        if deposit.node_id in self._id_index:
            idx = self._id_index[deposit.node_id]
            if deposit.weight > self.deposits[idx].weight:
                self.deposits[idx] = deposit
        else:
            self.deposits.append(deposit)
            self._id_index[deposit.node_id] = len(self.deposits) - 1
            if len(self.deposits) > self.max_size:
                # Remove lowest-weight
                min_idx = int(np.argmin([d.weight for d in self.deposits]))
                removed_id = self.deposits[min_idx].node_id
                self.deposits.pop(min_idx)
                # Rebuild index
                self._id_index = {d.node_id: i for i, d in enumerate(self.deposits)}

    def merge(self, other: 'DAGShard') -> None:
        for d in other.deposits:
            self.add_deposit(d)

    def evaporate(self, current_time: int, half_life: int = 500) -> None:
        lam = np.log(2) / half_life
        to_keep = []
        for d in self.deposits:
            age = max(0, current_time - d.timestamp)
            d.weight *= np.exp(-lam * age)
            if d.weight >= 0.01:
                to_keep.append(d)
        self.deposits = to_keep
        self._id_index = {d.node_id: i for i, d in enumerate(self.deposits)}

    def get_gradient_at(self, position: np.ndarray, radius: float = 5.0) -> np.ndarray:
        gradient = np.zeros(2)
        total_w = 0.0
        for d in self.deposits:
            delta = d.position - position
            dist = np.linalg.norm(delta)
            if 0.1 < dist < radius:
                w = d.weight / (dist ** 2)
                gradient += (delta / dist) * w * d.gradient_value
                total_w += w
        if total_w > 1e-6:
            gradient /= total_w
        return gradient

    def summary_vector(self) -> np.ndarray:
        if not self.deposits:
            return np.zeros(4)
        weights = [d.weight for d in self.deposits]
        positions = np.array([d.position for d in self.deposits])
        return np.array([
            np.mean(weights),
            len(self.deposits) / 100.0,
            np.mean(positions[:, 0]) / 50.0,
            np.mean(positions[:, 1]) / 50.0,
        ])


def sign_deposit(deposit: PheromoneDeposit, private_key: bytes) -> bytes:
    return hmac.new(private_key, deposit.to_bytes(), hashlib.sha256).digest()


def verify_deposit(deposit: PheromoneDeposit, known_keys: List[bytes]) -> bool:
    msg = deposit.to_bytes()
    for key in known_keys:
        expected = hmac.new(key, msg, hashlib.sha256).digest()
        if hmac.compare_digest(deposit.signature, expected):
            return True
    return False
