"""
Swarm environment: heterogeneous bots, DAG gossip, pheromone, formation rewards.
"""
import numpy as np
from bot import TypeABot, TypeBBot


class SwarmEnv:
    def __init__(self, n_type_a: int = 24, n_type_b: int = 8,
                 arena_size: float = 50.0, target_spacing: float = 5.0,
                 seed: int = 42, use_dag: bool = True,
                 verify_signatures: bool = True,
                 structure_bonus_weight: float = 1.0):
        self.n_type_a = n_type_a
        self.n_type_b = n_type_b
        self.n_bots = n_type_a + n_type_b
        self.arena_size = arena_size
        self.target_spacing = target_spacing
        self.use_dag = use_dag
        self.verify_signatures = verify_signatures
        self.structure_bonus_weight = structure_bonus_weight
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.timestep = 0
        self.bots = []
        self.bot_ids = []
        self._structure_hold_count = 0
        self.reset()

    def _make_bots(self):
        bots = []
        positions = self.rng.uniform(5, self.arena_size - 5, (self.n_bots, 2))
        keys = [self.rng.bytes(16) for _ in range(self.n_bots)]

        for i in range(self.n_type_a):
            b = TypeABot(f"A{i}", positions[i], keys[i], self.arena_size)
            bots.append(b)
        for i in range(self.n_type_b):
            b = TypeBBot(f"B{i}", positions[self.n_type_a + i],
                         keys[self.n_type_a + i], self.arena_size)
            bots.append(b)

        # Share known keys
        all_keys = keys
        for bot in bots:
            bot.known_keys = all_keys
        return bots

    def reset(self):
        np.random.seed(self.seed)
        self.rng = np.random.RandomState(self.seed)
        self.timestep = 0
        self._structure_hold_count = 0
        self.bots = self._make_bots()
        self.bot_ids = [b.bot_id for b in self.bots]
        return self._get_obs_dict()

    def _get_obs_dict(self):
        return {b.bot_id: b.get_observation(self.bots, self.timestep)
                for b in self.bots}

    def step(self, actions_dict: dict):
        # 1. Apply actions
        for bot in self.bots:
            if bot.bot_id in actions_dict:
                bot.step(actions_dict[bot.bot_id])

        # 2. Deposit pheromone
        pgrad = self._compute_formation_gradient()
        for bot in self.bots:
            bot.deposit_pheromone(pgrad, self.timestep)

        # 3. DAG gossip
        if self.use_dag:
            for i, bot_a in enumerate(self.bots):
                for bot_b in self.bots[i+1:]:
                    bot_a.exchange_dag(bot_b, verify=self.verify_signatures)

        # 4. Evaporate every 50 steps
        if self.timestep % 50 == 0:
            for bot in self.bots:
                bot.dag_shard.evaporate(self.timestep)

        self.timestep += 1

        # 5. Rewards
        r_form = self.compute_formation_reward()
        r_struct = self.compute_structure_bonus()
        r_energy = self.compute_energy_penalty(actions_dict)
        total_r = r_form + self.structure_bonus_weight * r_struct + r_energy

        reward_dict = {b.bot_id: total_r for b in self.bots}
        obs_dict = self._get_obs_dict()
        done = (self.timestep >= 200)
        info = self.get_metrics()
        info['r_form'] = r_form
        info['r_struct'] = r_struct
        info['r_energy'] = r_energy
        return obs_dict, reward_dict, done, info

    def _compute_formation_gradient(self) -> float:
        """Scalar pheromone value encoding formation quality (higher = better)."""
        err = abs(self.compute_formation_reward())
        return max(0.0, 1.0 - err)

    def compute_formation_reward(self) -> float:
        errors = []
        for i, bi in enumerate(self.bots):
            for bj in self.bots[i+1:]:
                delta = bi.position - bj.position
                # Toroidal distance
                dx = delta[0]; dy = delta[1]
                dx = dx - self.arena_size * round(dx / self.arena_size)
                dy = dy - self.arena_size * round(dy / self.arena_size)
                dist = np.sqrt(dx**2 + dy**2)
                if dist < 15.0:
                    errors.append(abs(dist - self.target_spacing))
        if not errors:
            return 0.0
        return -np.mean(errors)

    def compute_energy_penalty(self, actions_dict: dict) -> float:
        total = 0.0
        for bot in self.bots:
            if bot.bot_type == 'A' and bot.bot_id in actions_dict:
                act = actions_dict[bot.bot_id]
                total += 0.01 * (abs(act[0]) + abs(act[1]))
        return -total / max(1, self.n_type_a)

    def compute_structure_bonus(self) -> float:
        b_bots = [b for b in self.bots if b.bot_type == 'B']
        a_bots = [b for b in self.bots if b.bot_type == 'A']
        thresh = self.target_spacing * 1.5
        for i, bi in enumerate(b_bots):
            for bj in b_bots[i+1:]:
                if np.linalg.norm(bi.position - bj.position) < thresh:
                    # Check if any Type A bridges them
                    for ak in a_bots:
                        di = np.linalg.norm(ak.position - bi.position)
                        dj = np.linalg.norm(ak.position - bj.position)
                        if di < self.target_spacing and dj < self.target_spacing:
                            self._structure_hold_count += 1
                            return 1.0
        self._structure_hold_count = 0
        return 0.0

    def get_metrics(self) -> dict:
        err = abs(self.compute_formation_reward())
        dag_nodes = [len(b.dag_shard.deposits) for b in self.bots]
        dag_cov = np.mean([n > 5 for n in dag_nodes])
        struct = self.compute_structure_bonus()
        return {
            'formation_error': err,
            'dag_coverage': dag_cov,
            'dag_nodes_mean': np.mean(dag_nodes),
            'structure_detected': struct > 0,
            'timestep': self.timestep,
        }
