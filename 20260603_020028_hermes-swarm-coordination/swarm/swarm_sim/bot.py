```python
"""
Type A and Type B robot implementations.
"""

import numpy as np
from typing import List, Tuple
from dag_module import DAGShard, PheromoneDeposit, sign_deposit, verify_deposit


class Bot:
    """Base class for swarm robots."""
    
    def __init__(self, bot_id: str, bot_type: str, position: np.ndarray, 
                 private_key: bytes, max_speed: float = 1.0):
        self.bot_id = bot_id
        self.bot_type = bot_type  # 'A' or 'B'
        self.position = np.array(position, dtype=np.float32)
        self.heading = np.random.uniform(0, 2 * np.pi)
        self.private_key = private_key
        self.max_speed = max_speed
        self.dt = 0.1  # Timestep
        
        # DAG shard
        max_shard_size = 50 if bot_type == 'A' else 200
        self.dag_shard = DAGShard(max_size=max_shard_size)
        
        # Known public keys (would contain team's keys in practice)
        self.known_keys: List[bytes] = []
    
    def sense_neighbors(self, all_bots: List['Bot'], radius: float = 8.0) -> List[Tuple]:
        """
        Sense neighboring bots within radius.
        Returns list of (relative_bearing, distance, bot_id, bot_type).
        """
        neighbors = []
        for bot in all_bots:
            if bot.bot_id == self.bot_id:
                continue
            
            delta = bot.position - self.position
            distance = np.linalg.norm(delta)
            
            if distance < radius and distance > 0.1:
                # Relative bearing in [-pi, pi]
                absolute_bearing = np.arctan2(delta[1], delta[0])
                relative_bearing = absolute_bearing - self.heading
                # Normalize to [-pi, pi]
                relative_bearing = np.arctan2(np.sin(relative_bearing), np.cos(relative_bearing))
                
                neighbors.append((relative_bearing, distance, bot.bot_id, bot.bot_type))
        
        return neighbors
    
    def sense_pheromone(self) -> np.ndarray:
        """Get pheromone gradient at current position from own DAG shard."""
        return self.dag_shard.get_gradient_at(self.position)
    
    def exchange_dag(self, other_bot: 'Bot') -> None:
        """
        Exchange DAG shards with another bot if within radius 5.0.
        Verify signatures before accepting deposits.
        """
        delta = other_bot.position - self.position
        distance = np.linalg.norm(delta)
        
        if distance > 5.0:
            return
        
        # Bidirectional exchange with signature verification
        # Other bot's deposits going to this bot
        verified_deposits = []
        for deposit in other_bot.dag_shard.deposits:
            # Verify using other bot's private key (in real scenario, would use public key)
            if verify_deposit(deposit, [other_bot.private_key]):
                verified_deposits.append(deposit)
        
        for deposit in verified_deposits:
            self.dag_shard.add_deposit(deposit)
        
        # This bot's deposits going to other bot
        verified_deposits = []
        for deposit in self.dag_shard.deposits:
            if verify_deposit(deposit, [self.private_key]):
                verified_deposits.append(deposit)
        
        for deposit in verified_deposits:
            other_bot.dag_shard.add_deposit(deposit)
    
    def deposit_pheromone(self, gradient_value: float, current_time: int) -> None:
        """Create signed deposit and add to own shard."""
        node_id = f"{self.bot_id}_{current_time}_{np.random.randint(0, 10000)}"
        deposit = PheromoneDeposit(
            node_id=node_id,
            position=np.array(self.position),
            gradient_value=gradient_value,
            timestamp=current_time,
            bot_type=self.bot_type,
            signature=b'',  # Will be signed
            weight=1.0
        )
        
        # Sign the deposit
        deposit.signature = sign_deposit(deposit, self.private_key)
        
        # Add to own shard
        self.dag_shard.add_deposit(deposit)


class TypeABot(Bot):
    """Type A bot: mobile, differential drive, explores."""
    
    def __init__(self, bot_id: str, position: np.ndarray, private_key: bytes):
        super().__init__(bot_id, 'A', position, private_key, max_speed=1.0)
    
    def step(self, action: np.ndarray, arena_size: float = 50.0) -> None:
        """
        Execute action: [omega_L, omega_R] in [-1, 1].
        Differential drive model.
        """
        omega_L, omega_R = action[0], action[1]
        
        # Update heading based on differential drive
        delta_heading = (omega_R - omega_L) * self.dt
        self.heading += delta_heading
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))
        
        # Compute forward speed
        speed = (omega_L + omega_R) / 2.0 * self.max_speed
        
        # Update position
        self.position[0] += speed * np.cos(self.heading) * self.dt
        self.position[1] += speed * np.sin(self.heading) * self.dt
        
        # Wrap around (toroidal)
        self.position[0] = self.position[0] % arena_size
        self.position[1] = self.position[1] % arena_size
    
    def get_observation(self, all_bots: List[Bot], current_time: int) -> np.ndarray:
        """
        Return 20-element observation vector.
        """
        obs = np.zeros(20, dtype=np.float32)
        
        # Sense neighbors
        neighbors = self.sense_neighbors(all_bots, radius=8.0)
        neighbors.sort(key=lambda x: x[1])  # Sort by distance
        
        # Fill neighbor info (up to 4 neighbors, 2 values each = 8 values)
        for i, (rel_bearing, distance, bot_id, bot_type) in enumerate(neighbors[:4]):
            obs[2*i] = rel_bearing / np.pi
            obs[2*i + 1] = distance / 10.0
        
        # Pheromone gradient
        gradient = self.sense_pheromone()
        obs[8] = gradient[0]
        obs[9] = gradient[1]
        
        # DAG summary
        summary = self.dag_shard.summary_vector()
        obs[10:14] = summary
        
        # Own type (0.0 for Type A)
        obs[14] = 0.0
        
        # Position normalized
        obs[15] = self.position[0] / 50.0
        obs[16] = self.position[1] / 50.0
        
        # Heading normalized
        obs[17] = self.heading / np.pi
        
        # Padding
        obs[18] = 0.0
        obs[19] = 0.0
        
        return obs


class TypeBBot(Bot):
    """Type B bot: stationary/slow, docks at structure sites."""
    
    def __init__(self, bot_id: str, position: np.ndarray, private_key: bytes):
        super().__init__(bot_id, 'B', position, private_key, max_speed=0.3)
        self.docked = False
    
    def step(self, action: np.ndarray, arena_size: float = 50.0) -> None:
        """
        Execute action: [reposition_scalar, dock_binary].
        Move slowly in heading direction, optionally dock.
        """
        reposition_scalar, dock_binary = action[0], action[1]
        
        # Move in heading direction
        speed = reposition_scalar * 0.2 * self.max_speed
        self.position[0] += speed * np.cos(self.heading) * self.dt
        self.position[1] += speed * np.sin(self.heading) * self.dt
        
        # Wrap around (toroidal)
        self.position[0] = self.position[0] % arena_size
        self.position[1] = self.position[1] % arena_size
        
        # Docking
        if dock_binary > 0.5:
            self.docked = True
        else:
            self.docked = False
    
    def get_observation(self, all_bots: List[Bot], current_time: int) -> np.ndarray:
        """
        Return 20-element observation vector (same format as Type A but with own_type=1.0).
        """
        obs = np.zeros(20, dtype=np.float32)
        
        # Sense neighbors
        neighbors = self.sense_neighbors(all_bots, radius=8.0)
        neighbors.sort(key=lambda x: x[1])  # Sort by distance
        
        # Fill neighbor info (up to 4 neighbors)
        for i, (rel_bearing, distance, bot_id, bot_type) in enumerate(neighbors[:4]):
            obs[2*i] = rel_bearing / np.pi
            obs[2*i + 1] = distance / 10.0
        
        # Pheromone gradient
        gradient = self.sense_pheromone()
        obs[8] = gradient[0]
        obs[9] = gradient[1]
        
        # DAG summary
        summary = self.dag_shard.summary_vector()
        obs[10:14] = summary
        
        # Own type (1.0 for Type B)
        obs[14] = 1.0
        
        # Position normalized
        obs[15] = self.position[0] / 50.0
        obs[16] = self.position[1] / 50.0
        
        # Heading normalized
        obs[17] = self.heading / np.pi
        
        # Docking status
        obs[18] = float(self.docked)
        obs[19] = 0.0
        
        return obs
```

---