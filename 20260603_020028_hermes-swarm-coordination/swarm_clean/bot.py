"""
Type A (Locomotion) and Type B (Structure) bot implementations.
"""
import numpy as np
from dag_module import DAGShard, PheromoneDeposit, sign_deposit, verify_deposit


class Bot:
    def __init__(self, bot_id: str, bot_type: str, position: np.ndarray,
                 private_key: bytes, arena_size: float = 50.0):
        self.bot_id = bot_id
        self.bot_type = bot_type
        self.position = np.array(position, dtype=float)
        self.heading = np.random.uniform(0, 2 * np.pi)
        self.private_key = private_key
        self.arena_size = arena_size
        self.max_speed = 1.0
        self.dt = 0.1
        self.docked = False
        self._deposit_counter = 0

        max_shard = 50 if bot_type == 'A' else 200
        self.dag_shard = DAGShard(max_size=max_shard)
        self.known_keys: list = []  # filled by environment

    def sense_neighbors(self, all_bots, radius: float = 8.0):
        neighbors = []
        for bot in all_bots:
            if bot.bot_id == self.bot_id:
                continue
            delta = bot.position - self.position
            dist = np.linalg.norm(delta)
            if 0.1 < dist < radius:
                abs_bear = np.arctan2(delta[1], delta[0])
                rel_bear = np.arctan2(np.sin(abs_bear - self.heading),
                                      np.cos(abs_bear - self.heading))
                neighbors.append((rel_bear, dist, bot.bot_id, bot.bot_type))
        return neighbors

    def sense_pheromone(self) -> np.ndarray:
        return self.dag_shard.get_gradient_at(self.position)

    def exchange_dag(self, other_bot: 'Bot', verify: bool = True) -> None:
        delta = other_bot.position - self.position
        if np.linalg.norm(delta) > 5.0:
            return
        # Accept other bot's deposits
        for dep in other_bot.dag_shard.deposits:
            if not verify or verify_deposit(dep, [other_bot.private_key]):
                self.dag_shard.add_deposit(dep)
        # Give own deposits to other bot
        for dep in self.dag_shard.deposits:
            if not verify or verify_deposit(dep, [self.private_key]):
                other_bot.dag_shard.add_deposit(dep)

    def deposit_pheromone(self, gradient_value: float, current_time: int) -> None:
        self._deposit_counter += 1
        node_id = f"{self.bot_id}_{current_time}_{self._deposit_counter}"
        dep = PheromoneDeposit(
            node_id=node_id,
            position=self.position.copy(),
            gradient_value=gradient_value,
            timestamp=current_time,
            bot_type=self.bot_type,
            signature=b'',
            weight=1.0,
        )
        dep.signature = sign_deposit(dep, self.private_key)
        self.dag_shard.add_deposit(dep)

    def get_observation(self, all_bots, current_time: int) -> np.ndarray:
        neighbors = self.sense_neighbors(all_bots, radius=8.0)
        neighbors.sort(key=lambda x: x[1])
        obs = np.zeros(20)
        for i, (bear, dist, _, btype) in enumerate(neighbors[:4]):
            obs[i*2] = bear / np.pi
            obs[i*2+1] = dist / 10.0
        pgrad = self.sense_pheromone()
        obs[8] = np.clip(pgrad[0], -2, 2) / 2.0
        obs[9] = np.clip(pgrad[1], -2, 2) / 2.0
        dag_sum = self.dag_shard.summary_vector()
        obs[10:14] = dag_sum
        obs[14] = 0.0 if self.bot_type == 'A' else 1.0
        obs[15] = self.position[0] / self.arena_size
        obs[16] = self.position[1] / self.arena_size
        obs[17] = self.heading / np.pi
        # obs[18], obs[19] = 0 padding
        return obs


class TypeABot(Bot):
    def __init__(self, bot_id, position, private_key, arena_size=50.0):
        super().__init__(bot_id, 'A', position, private_key, arena_size)
        self.last_omega = np.zeros(2)

    def step(self, action: np.ndarray) -> None:
        omega_L, omega_R = np.clip(action, -1, 1)
        self.last_omega = np.array([omega_L, omega_R])
        # Differential drive
        self.heading += (omega_R - omega_L) * self.dt
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))
        speed = (omega_L + omega_R) / 2.0 * self.max_speed
        self.position[0] += np.cos(self.heading) * speed * self.dt
        self.position[1] += np.sin(self.heading) * speed * self.dt
        # Toroidal wrap
        self.position %= self.arena_size


class TypeBBot(Bot):
    def __init__(self, bot_id, position, private_key, arena_size=50.0):
        super().__init__(bot_id, 'B', position, private_key, arena_size)
        self.reposition_dist = 0.0

    def step(self, action: np.ndarray) -> None:
        reposition_scalar, dock_binary = action
        self.reposition_dist = abs(reposition_scalar) * 0.2
        if not self.docked:
            move = reposition_scalar * 0.2
            self.position[0] += np.cos(self.heading) * move
            self.position[1] += np.sin(self.heading) * move
            self.position %= self.arena_size
        self.docked = dock_binary > 0.5
