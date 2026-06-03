```python
"""
Swarm environment with heterogeneous bots.
"""

import numpy as np
from typing import Dict, Tuple, Any
from bot import TypeABot, TypeBBot, Bot


class SwarmEnv:
    """Multi-agent swarm environment."""
    
    def __init__(self, n_type_a: int = 24, n_type_b: int = 8, 
                 arena_size: float = 50.0, target_spacing: float = 5.0, seed: int = 42):
        self.n_type_a = n_type_a
        self.n_type_b = n_type_b
        self.arena_size = arena_size
        self.target_spacing = target_spacing
        self.timestep = 0
        
        np.random.seed(seed)
        self.rng = np.random.RandomState(seed)
        
        # Initialize bots
        self.bots: Dict[str, Bot] = {}
        
        # Type A bots
        for i in range(n_type_a):
            bot_id = f"A_{i}"
            pos = self.rng.uniform(0, arena_size, 2)
            private_key = self.rng.bytes(16)
            self.bots[bot_id] = TypeABot(bot_id, pos, private_key)
        
        # Type B bots
        for i in range(n_type_b):
            bot_id = f"B_{i}"
            pos = self.rng.uniform(0, arena_size, 2)
            private_key = self.rng.bytes(16)
            self.bots[bot_id] = TypeBBot(bot_id, pos, private_key)
        
        # Broadcast all public keys to all bots
        all_private_keys = [bot.private_key for bot in self.bots.values()]
        for bot in self.bots.values():
            bot.known_keys = all_private_keys
    
    def reset(self) -> Dict[str, np.ndarray]:
        """Reset environment and return initial observations."""
        self.timestep = 0
        
        # Randomize positions
        for bot in self.bots.values():
            bot.position = self.rng.uniform(0, self.arena_size, 2)
            bot.heading = self.rng.uniform(0, 2 * np.pi)
            bot.dag_shard.deposits = []
            if hasattr(bot, 'docked'):
                bot.docked = False
        
        return self.get_observations()
    
    def get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for all bots."""
        obs_dict = {}
        for bot_id, bot in self.bots.items():
            obs_dict[bot_id] = bot.get_observation(list(self.bots.values()), self.timestep)
        return obs_dict
    
    def step(self, actions_dict: Dict[str, np.ndarray]) -> Tuple[Dict, Dict, bool, Dict]:
        """
        Execute one environment step.
        Returns: observations, rewards, done, info
        """
        # 1. Apply actions
        for bot_id, action in actions_dict.items():
            if bot_id in self.bots:
                self.bots[bot_id].step(action, self.arena_size)
        
        # 2. Deposit pheromone
        for bot in self.bots.values():
            gradient_value = 0.5 + 0.5 * np.random.rand()  # Random gradient
            bot.deposit_pheromone(gradient_value, self.timestep)