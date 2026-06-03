```python
"""
Neural network policy with numpy backend.
"""

import numpy as np
from typing import Tuple


class GNNPolicy:
    """Simplified GNN policy using numpy."""
    
    def __init__(self, obs_dim: int = 20, hidden_dim: int = 32, 
                 action_dim_a: int = 2, action_dim_b: int = 2, seed: int = 0):
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.action_dim_a = action_dim_a
        self.action_dim_b = action_dim_b
        
        np.random.seed(seed)
        
        # Type A policy: obs -> hidden -> action
        self.w_a_1 = np.random.randn(obs_dim, hidden_dim) * 0.01
        self.b_a_1 = np.zeros(hidden_dim)
        self.w_a_2 = np.random.randn(hidden_dim, action_dim_a) * 0.01
        self.b_a_2 = np.zeros(action_dim_a)
        
        # Type B policy: obs -> hidden -> action
        self.w_b_1 = np.random.randn(obs_dim, hidden_dim) * 0.01
        self.b_b_1 = np.zeros(hidden_dim)
        self.w_b_2 = np.random.randn(hidden_dim, action_dim_b) * 0.01
        self.b_b_2 = np.zeros(action_dim_b)
    
    def forward_type_a(self, obs: np.ndarray) -> np.ndarray:
        """
        Forward pass for Type A bot(s).
        obs shape: (N, 20) or (20,)
        Returns: (N, 2) or (2,)
        """
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # Hidden layer with tanh activation
        hidden = np.tanh(obs @ self.w_a_1 + self.b_a_1)
        
        # Output layer with tanh activation
        action = np.tanh(hidden @ self.w_a_2 + self.b_a_2)
        
        if squeeze:
            action = action.squeeze()
        
        return action
    
    def forward_type_b(self, obs: np.ndarray) -> np.ndarray:
        """
        Forward pass for Type B bot(s).
        obs shape: (N, 20) or (20,)
        Returns: (N, 2) or (2,)
        """
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # Hidden layer with tanh activation
        hidden = np.tanh(obs @ self.w_b_1 + self.b_b_1)
        
        # Output layer with tanh activation
        action = np.tanh(hidden @ self.w_b_2 + self.b_b_2)
        
        if squeeze:
            action = action.squeeze()
        
        return action
    
    def get_weights(self) -> np.ndarray:
        """Return all weights as a flat array."""
        weights = []
        
        # Type A weights
        weights.append(self.w_a_1.flatten())
        weights.append(self.b_a_1.flatten())
        weights.append(self.w_a_2.flatten())
        weights.append(self.b_a_2.flatten())
        
        # Type B weights
        weights.append(self.w_b_