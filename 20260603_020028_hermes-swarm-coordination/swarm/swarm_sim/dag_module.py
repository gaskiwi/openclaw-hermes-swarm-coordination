```python
"""
DAG-based pheromone map with signature verification.
"""

import hashlib
import hmac
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class PheromoneDeposit:
    """Represents a single pheromone deposit node in the DAG."""
    node_id: str
    position: np.ndarray  # [x, y]
    gradient_value: float
    timestamp: int
    bot_type: str  # 'A' or 'B'
    signature: bytes
    weight: float
    
    def to_dict(self) -> dict:
        """Convert deposit to dictionary for hashing."""
        return {
            'node_id': self.node_id,
            'position_x': float(self.position[0]),
            'position_y': float(self.position[1]),
            'gradient_value': float(self.gradient_value),
            'timestamp': int(self.timestamp),
            'bot_type': str(self.bot_type),
        }


class DAGShard:
    """Holds and manages pheromone deposits for a bot."""
    
    def __init__(self, max_size: int = 50):
        self.deposits: List[PheromoneDeposit] = []
        self.max_size = max_size
    
    def add_deposit(self, deposit: PheromoneDeposit) -> None:
        """Add a deposit to the shard, maintaining max_size constraint."""
        # Check if deposit already exists
        existing_idx = None
        for i, d in enumerate(self.deposits):
            if d.node_id == deposit.node_id:
                existing_idx = i
                break
        
        if existing_idx is not None:
            # Keep the higher-weight version
            if deposit.weight > self.deposits[existing_idx].weight:
                self.deposits[existing_idx] = deposit
        else:
            self.deposits.append(deposit)
            # Remove lowest-weight deposit if exceeding max_size
            if len(self.deposits) > self.max_size:
                self.deposits.sort(key=lambda d: d.weight)
                self.deposits.pop(0)
    
    def merge(self, other: 'DAGShard') -> None:
        """Merge another shard into this one, deduplicating by node_id."""
        for deposit in other.deposits:
            self.add_deposit(deposit)
    
    def evaporate(self, current_time: int, half_life: int = 500) -> None:
        """
        Apply exponential decay to deposit weights.
        weight *= exp(-lambda * age) where lambda = ln(2) / half_life
        """
        lambda_decay = np.log(2) / half_life
        to_remove = []
        
        for deposit in self.deposits:
            age = current_time - deposit.timestamp
            decay_factor = np.exp(-lambda_decay * age)
            deposit.weight *= decay_factor
            
            # Mark for removal if weight too small
            if deposit.weight < 0.01:
                to_remove.append(deposit)
        
        # Remove low-weight deposits
        for deposit in to_remove:
            self.deposits.remove(deposit)
    
    def get_gradient_at(self, position: np.ndarray, radius: float = 5.0) -> np.ndarray:
        """
        Return weighted gradient vector at position.
        Sums normalized (position - deposit_position) weighted by weight / distance^2,
        only from deposits within radius.
        """
        gradient = np.array([0.0, 0.0])
        total_weight = 0.0
        
        for deposit in self.deposits:
            delta = position - deposit.position
            distance = np.linalg.norm(delta)
            
            if distance < radius and distance > 0.1:  # Avoid division by tiny distance
                # Weight by deposit.weight / distance^2
                contrib_weight = deposit.weight / (distance ** 2)
                # Normalize direction and scale by weight
                direction = delta / distance
                gradient += direction * contrib_weight * deposit.gradient_value
                total_weight += contrib_weight
        
        # Normalize by total weight
        if total_weight > 0.01:
            gradient /= total_weight
        
        return gradient
    
    def summary_vector(self) -> np.ndarray:
        """
        Return 4-element summary: [mean_weight, num_nodes, mean_x, mean_y] normalized.
        """
        if not self.deposits:
            return np.array([0.0, 0.0, 0.0, 0.0])
        
        mean_weight = np.mean([d.weight for d in self.deposits])
        num_nodes = float(len(self.deposits))
        positions = np.array([d.position for d in self.deposits])
        mean_x = np.mean(positions[:, 0])
        mean_y = np.mean(positions[:, 1])
        
        # Normalize: mean_weight in [0,1], num_nodes relative to max, positions relative to arena
        summary = np.array([
            min(mean_weight, 1.0),  # Weight already in [0,1] range
            min(num_nodes / 100.0, 1.0),  # Normalize by some reference max
            (mean_x % 100.0) / 100.0,  # Wrap and normalize
            (mean_y % 100.0) / 100.0,
        ])
        
        return summary


def sign_deposit(deposit: PheromoneDeposit, private_key_bytes: bytes) -> bytes:
    """
    Sign deposit using HMAC-SHA256 (mock Ed25519).
    """
    deposit_dict = deposit.to_dict()
    message = str(sorted(deposit_dict.items())).encode('utf-8')
    signature = hmac.new(private_key_bytes, message, hashlib.sha256).digest()
    return signature


def verify_deposit(deposit: PheromoneDeposit, known_keys: List[bytes]) -> bool:
    """
    Verify that deposit signature matches one of the known keys.
    """
    deposit_dict = deposit.to_dict()
    message = str(sorted(deposit_dict.items())).encode('utf-8')
    
    for key in known_keys:
        expected_sig = hmac.new(key, message, hashlib.sha256).digest()
        if hmac.compare_digest(deposit.signature, expected_sig):
            return True
    
    return False
```

---