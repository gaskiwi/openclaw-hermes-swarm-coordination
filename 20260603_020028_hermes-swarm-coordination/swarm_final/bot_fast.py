"""
Optimized bot with:
1. HMAC verification only at gossip exchange (not per-deposit read)
2. Signature cache: valid sigs stored as set, skip re-verify
3. Batch-action-ready (policy acts on all bots before stepping)
"""
import numpy as np
import hashlib, hmac
from dag_module_fast import DAGShard, PheromoneDeposit, sign_deposit, verify_deposit


class Bot:
    def __init__(self, bot_id, bot_type, position, private_key, arena_size=50.0):
        self.bot_id = bot_id
        self.bot_type = bot_type
        self.position = np.array(position, dtype=np.float64)
        self.heading = np.random.uniform(0, 2*np.pi)
        self.private_key = private_key
        self.arena_size = arena_size
        self.max_speed = 1.0
        self.dt = 0.1
        self.docked = False
        self._deposit_counter = 0
        max_shard = 50 if bot_type == 'A' else 200
        self.dag_shard = DAGShard(max_size=max_shard)
        self.known_keys = []
        self._verified_ids = set()  # cache of accepted node_ids

    def deposit_pheromone(self, gradient_value: float, current_time: int):
        self._deposit_counter += 1
        node_id = f"{self.bot_id}_{current_time}_{self._deposit_counter}"
        dep = PheromoneDeposit(node_id, self.position.copy(), gradient_value,
                               current_time, self.bot_type, b'', 1.0)
        dep.signature = sign_deposit(dep, self.private_key)
        self.dag_shard.add_deposit(dep)
        self._verified_ids.add(node_id)

    def exchange_dag(self, other_bot: 'Bot', verify: bool = True) -> None:
        if np.linalg.norm(self.position - other_bot.position) > 5.0:
            return
        # Pull from other_bot → self
        for dep in other_bot.dag_shard.deposits:
            if dep.node_id not in self._verified_ids:
                if not verify or verify_deposit(dep, [other_bot.private_key]):
                    self.dag_shard.add_deposit(dep)
                    self._verified_ids.add(dep.node_id)
        # Push self → other_bot
        for dep in self.dag_shard.deposits:
            if dep.node_id not in other_bot._verified_ids:
                if not verify or verify_deposit(dep, [self.private_key]):
                    other_bot.dag_shard.add_deposit(dep)
                    other_bot._verified_ids.add(dep.node_id)

    def get_observation_cached(self, positions_matrix, bot_list, current_time: int):
        """Vectorized observation using pre-computed position matrix."""
        obs = np.zeros(20, dtype=np.float32)
        my_idx = bot_list.index(self)
        delta = positions_matrix - self.position
        dists = np.sqrt((delta**2).sum(axis=1))
        dists[my_idx] = 1e6

        within = np.where(dists < 8.0)[0]
        nearest = within[np.argsort(dists[within])[:4]]
        for slot, idx in enumerate(nearest):
            d = delta[idx]
            abs_bear = np.arctan2(d[1], d[0])
            rel_bear = np.arctan2(np.sin(abs_bear - self.heading),
                                  np.cos(abs_bear - self.heading))
            obs[slot*2]   = rel_bear / np.pi
            obs[slot*2+1] = dists[idx] / 10.0

        pgrad = self.dag_shard.get_gradient_at(self.position)
        obs[8]  = np.clip(pgrad[0], -2, 2) / 2.0
        obs[9]  = np.clip(pgrad[1], -2, 2) / 2.0
        obs[10:14] = self.dag_shard.summary_vector()
        obs[14] = 0.0 if self.bot_type == 'A' else 1.0
        obs[15] = self.position[0] / self.arena_size
        obs[16] = self.position[1] / self.arena_size
        obs[17] = self.heading / np.pi
        return obs


class TypeABot(Bot):
    def __init__(self, bot_id, position, private_key, arena_size=50.0):
        super().__init__(bot_id, 'A', position, private_key, arena_size)
        self.last_omega = np.zeros(2)

    def step(self, action: np.ndarray):
        omega_L, omega_R = np.clip(action, -1, 1)
        self.last_omega[:] = [omega_L, omega_R]
        self.heading += (omega_R - omega_L) * self.dt
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))
        speed = (omega_L + omega_R) / 2.0 * self.max_speed
        self.position[0] += np.cos(self.heading) * speed * self.dt
        self.position[1] += np.sin(self.heading) * speed * self.dt
        self.position %= self.arena_size


class TypeBBot(Bot):
    def __init__(self, bot_id, position, private_key, arena_size=50.0):
        super().__init__(bot_id, 'B', position, private_key, arena_size)

    def step(self, action: np.ndarray):
        reposition_scalar, dock_binary = action
        self.docked = dock_binary > 0.5
        if not self.docked:
            move = reposition_scalar * 0.2
            self.position[0] += np.cos(self.heading) * move
            self.position[1] += np.sin(self.heading) * move
            self.position %= self.arena_size
