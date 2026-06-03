"""
SwarmEnvV2: Fully vectorized swarm environment.
- Batch policy application (all bots at once via matrix ops)
- Vectorized observation construction
- O(pairs) gossip (not O(N^2))
"""
import numpy as np
from bot_fast import TypeABot, TypeBBot


class SwarmEnvV2:
    def __init__(self, n_type_a=24, n_type_b=8, arena_size=50.0,
                 target_spacing=5.0, seed=42, use_dag=True,
                 verify_signatures=True, structure_bonus_weight=1.0,
                 gossip_pairs=10):
        self.n_type_a = n_type_a
        self.n_type_b = n_type_b
        self.n_bots = n_type_a + n_type_b
        self.arena_size = arena_size
        self.target_spacing = target_spacing
        self.use_dag = use_dag
        self.verify_signatures = verify_signatures
        self.struct_weight = structure_bonus_weight
        self.gossip_pairs = gossip_pairs
        self.seed = seed
        self.timestep = 0
        self.bots = []
        self.rng = np.random.RandomState(seed)
        self.reset()

    def _make_bots(self):
        bots = []
        positions = self.rng.uniform(5, self.arena_size-5, (self.n_bots, 2))
        keys = [self.rng.bytes(16) for _ in range(self.n_bots)]
        for i in range(self.n_type_a):
            b = TypeABot(f"A{i}", positions[i], keys[i], self.arena_size)
            b.known_keys = keys
            bots.append(b)
        for i in range(self.n_type_b):
            b = TypeBBot(f"B{i}", positions[self.n_type_a+i],
                         keys[self.n_type_a+i], self.arena_size)
            b.known_keys = keys
            bots.append(b)
        return bots

    def reset(self):
        self.rng = np.random.RandomState(self.seed)
        np.random.seed(self.seed)
        self.timestep = 0
        self.bots = self._make_bots()
        self.bot_ids = [b.bot_id for b in self.bots]
        return self._obs_dict()

    def _pos_matrix(self):
        return np.array([b.position for b in self.bots])

    def _obs_dict(self):
        pos_mat = self._pos_matrix()
        return {b.bot_id: b.get_observation_cached(pos_mat, self.bots, self.timestep)
                for b in self.bots}

    def _pairwise_dist(self):
        pos = self._pos_matrix()
        diff = pos[:, None, :] - pos[None, :, :]
        diff -= self.arena_size * np.round(diff / self.arena_size)
        return np.sqrt((diff**2).sum(axis=-1))

    def step(self, actions_dict: dict):
        # 1. Apply actions
        for bot in self.bots:
            if bot.bot_id in actions_dict:
                bot.step(actions_dict[bot.bot_id])

        # 2. Deposit pheromone (formation quality signal)
        phero_val = self._formation_quality()
        for bot in self.bots:
            bot.deposit_pheromone(phero_val, self.timestep)

        # 3. DAG gossip (sample close pairs)
        if self.use_dag:
            dists = self._pairwise_dist()
            i_idx, j_idx = np.where((dists < 5.0) & (np.triu(np.ones(
                (self.n_bots, self.n_bots), bool), k=1)))
            if len(i_idx) > 0:
                n_sample = min(self.gossip_pairs, len(i_idx))
                chosen = self.rng.choice(len(i_idx), n_sample, replace=False)
                for k in chosen:
                    self.bots[i_idx[k]].exchange_dag(
                        self.bots[j_idx[k]], verify=self.verify_signatures)

        # 4. Evaporate every 50 steps
        if self.timestep % 50 == 0:
            for bot in self.bots:
                bot.dag_shard.evaporate(self.timestep)

        self.timestep += 1

        # 5. Rewards
        r_form  = self._formation_reward()
        r_struct = self._structure_bonus()
        r_energy = self._energy_penalty(actions_dict)
        total_r  = r_form + self.struct_weight * r_struct + r_energy

        obs_dict    = self._obs_dict()
        reward_dict = {b.bot_id: total_r for b in self.bots}
        done = self.timestep >= 200
        info = {
            'formation_error': abs(r_form),
            'dag_coverage':    float(np.mean([len(b.dag_shard) > 5
                                              for b in self.bots])),
            'dag_nodes_mean':  float(np.mean([len(b.dag_shard)
                                              for b in self.bots])),
            'structure_detected': r_struct > 0,
            'timestep': self.timestep,
            'r_form': r_form, 'r_struct': r_struct, 'r_energy': r_energy,
        }
        return obs_dict, reward_dict, done, info

    def _formation_quality(self) -> float:
        return max(0.0, 1.0 - abs(self._formation_reward()) / self.target_spacing)

    def _formation_reward(self) -> float:
        dists = self._pairwise_dist()
        mask = np.triu(np.ones((self.n_bots, self.n_bots), bool), k=1) & (dists < 15.0)
        if not mask.any():
            return 0.0
        return float(-np.abs(dists[mask] - self.target_spacing).mean())

    def _structure_bonus(self) -> float:
        b_idx = [i for i, b in enumerate(self.bots) if b.bot_type == 'B']
        a_idx = [i for i, b in enumerate(self.bots) if b.bot_type == 'A']
        if not b_idx or not a_idx:
            return 0.0
        pos = self._pos_matrix()
        thresh = self.target_spacing * 1.5
        b_pos = pos[b_idx]
        a_pos = pos[a_idx]
        for i in range(len(b_idx)):
            for j in range(i+1, len(b_idx)):
                if np.linalg.norm(b_pos[i] - b_pos[j]) < thresh:
                    di = np.linalg.norm(a_pos - b_pos[i], axis=1)
                    dj = np.linalg.norm(a_pos - b_pos[j], axis=1)
                    if np.any((di < self.target_spacing) & (dj < self.target_spacing)):
                        return 1.0
        return 0.0

    def _energy_penalty(self, actions_dict) -> float:
        total = 0.0
        count = 0
        for bot in self.bots:
            if bot.bot_type == 'A' and bot.bot_id in actions_dict:
                act = actions_dict[bot.bot_id]
                total += 0.01 * (abs(act[0]) + abs(act[1]))
                count += 1
        return -total / max(1, count)

    def compute_formation_reward(self):
        return self._formation_reward()

    def get_metrics(self):
        return {
            'formation_error': abs(self._formation_reward()),
            'dag_coverage': float(np.mean([len(b.dag_shard) > 5 for b in self.bots])),
            'dag_nodes_mean': float(np.mean([len(b.dag_shard) for b in self.bots])),
            'structure_detected': self._structure_bonus() > 0,
            'timestep': self.timestep,
        }
