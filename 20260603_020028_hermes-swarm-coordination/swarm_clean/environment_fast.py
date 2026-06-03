"""
Optimized SwarmEnv: vectorized distance calculations to handle N=128 bots efficiently.
Key optimizations:
- Vectorized formation reward (no Python loop)
- Vectorized neighbor sensing via position matrix
- DAG gossip: only exchange when randomly sampled (not all O(N^2) pairs per step)
- DAG summary cached per step
"""
import numpy as np
from bot import TypeABot, TypeBBot


class SwarmEnvFast:
    def __init__(self, n_type_a: int = 24, n_type_b: int = 8,
                 arena_size: float = 50.0, target_spacing: float = 5.0,
                 seed: int = 42, use_dag: bool = True,
                 verify_signatures: bool = True,
                 structure_bonus_weight: float = 1.0,
                 gossip_pairs_per_step: int = 20):  # limit O(N^2) gossip
        self.n_type_a = n_type_a
        self.n_type_b = n_type_b
        self.n_bots = n_type_a + n_type_b
        self.arena_size = arena_size
        self.target_spacing = target_spacing
        self.use_dag = use_dag
        self.verify_signatures = verify_signatures
        self.structure_bonus_weight = structure_bonus_weight
        self.gossip_pairs = min(gossip_pairs_per_step, self.n_bots)
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.timestep = 0
        self.bots = []
        self._structure_hold = 0
        self.reset()

    def _make_bots(self):
        bots = []
        positions = self.rng.uniform(5, self.arena_size - 5, (self.n_bots, 2))
        keys = [self.rng.bytes(16) for _ in range(self.n_bots)]
        for i in range(self.n_type_a):
            b = TypeABot(f"A{i}", positions[i], keys[i], self.arena_size)
            b.known_keys = keys
            bots.append(b)
        for i in range(self.n_type_b):
            b = TypeBBot(f"B{i}", positions[self.n_type_a + i],
                         keys[self.n_type_a + i], self.arena_size)
            b.known_keys = keys
            bots.append(b)
        return bots

    def reset(self):
        self.rng = np.random.RandomState(self.seed)
        self.timestep = 0
        self._structure_hold = 0
        self.bots = self._make_bots()
        self.bot_ids = [b.bot_id for b in self.bots]
        return self._get_obs_dict()

    def _positions(self):
        return np.array([b.position for b in self.bots])

    def _pairwise_distances(self):
        """Vectorized toroidal pairwise distances."""
        pos = self._positions()  # (N, 2)
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
        diff = diff - self.arena_size * np.round(diff / self.arena_size)
        return np.sqrt((diff**2).sum(axis=-1))  # (N, N)

    def _get_obs_dict(self):
        return {b.bot_id: self._fast_obs(b) for b in self.bots}

    def _fast_obs(self, bot):
        """Build observation vector with vectorized neighbor sensing."""
        obs = np.zeros(20)
        pos = self._positions()
        delta = pos - bot.position  # (N, 2)
        delta = delta - self.arena_size * np.round(delta / self.arena_size)
        dists = np.sqrt((delta**2).sum(axis=-1))  # (N,)
        dists[self.bots.index(bot)] = 1e6  # exclude self

        # 4 nearest neighbors within radius 8
        within = np.where(dists < 8.0)[0]
        nearest = within[np.argsort(dists[within])[:4]]
        for slot, idx in enumerate(nearest):
            d = delta[idx]
            abs_bear = np.arctan2(d[1], d[0])
            rel_bear = np.arctan2(np.sin(abs_bear - bot.heading),
                                  np.cos(abs_bear - bot.heading))
            obs[slot*2] = rel_bear / np.pi
            obs[slot*2+1] = dists[idx] / 10.0

        pgrad = bot.dag_shard.get_gradient_at(bot.position)
        obs[8] = np.clip(pgrad[0], -2, 2) / 2.0
        obs[9] = np.clip(pgrad[1], -2, 2) / 2.0
        obs[10:14] = bot.dag_shard.summary_vector()
        obs[14] = 0.0 if bot.bot_type == 'A' else 1.0
        obs[15] = bot.position[0] / self.arena_size
        obs[16] = bot.position[1] / self.arena_size
        obs[17] = bot.heading / np.pi
        return obs

    def step(self, actions_dict: dict):
        # 1. Apply actions
        for bot in self.bots:
            if bot.bot_id in actions_dict:
                bot.step(actions_dict[bot.bot_id])

        # 2. Deposit pheromone (scalar = formation quality proxy)
        pgrad = self._fast_formation_gradient()
        for bot in self.bots:
            bot.deposit_pheromone(pgrad, self.timestep)

        # 3. DAG gossip — sample random pairs to limit O(N^2) cost
        if self.use_dag:
            dists = self._pairwise_distances()
            # Find all pairs within gossip radius 5
            i_idx, j_idx = np.where((dists < 5.0) & (dists > 0))
            if len(i_idx) > 0:
                # Sample subset to limit compute
                n_sample = min(self.gossip_pairs, len(i_idx))
                chosen = self.rng.choice(len(i_idx), n_sample, replace=False)
                for k in chosen:
                    bi = self.bots[i_idx[k]]
                    bj = self.bots[j_idx[k]]
                    bi.exchange_dag(bj, verify=self.verify_signatures)

        # 4. Evaporate every 50 steps
        if self.timestep % 50 == 0:
            for bot in self.bots:
                bot.dag_shard.evaporate(self.timestep)

        self.timestep += 1

        # 5. Rewards
        r_form = self._fast_formation_reward()
        r_struct = self._fast_structure_bonus()
        r_energy = self._fast_energy_penalty(actions_dict)
        total_r = r_form + self.structure_bonus_weight * r_struct + r_energy

        reward_dict = {b.bot_id: total_r for b in self.bots}
        obs_dict = self._get_obs_dict()
        done = (self.timestep >= 200)
        info = self.get_metrics(r_form, r_struct, r_energy)
        return obs_dict, reward_dict, done, info

    def _fast_formation_gradient(self) -> float:
        err = abs(self._fast_formation_reward())
        return max(0.0, 1.0 - err / self.target_spacing)

    def _fast_formation_reward(self) -> float:
        dists = self._pairwise_distances()
        # Upper triangle, within radius 15
        mask = (dists < 15.0) & (np.triu(np.ones_like(dists, dtype=bool), k=1))
        if not mask.any():
            return 0.0
        errors = np.abs(dists[mask] - self.target_spacing)
        return -float(np.mean(errors))

    def _fast_energy_penalty(self, actions_dict: dict) -> float:
        total = 0.0
        count = 0
        for bot in self.bots:
            if bot.bot_type == 'A' and bot.bot_id in actions_dict:
                act = actions_dict[bot.bot_id]
                total += 0.01 * (abs(act[0]) + abs(act[1]))
                count += 1
        return -total / max(1, count)

    def _fast_structure_bonus(self) -> float:
        b_bots = [b for b in self.bots if b.bot_type == 'B']
        a_bots = [b for b in self.bots if b.bot_type == 'A']
        if not b_bots or not a_bots:
            return 0.0
        thresh = self.target_spacing * 1.5
        b_pos = np.array([b.position for b in b_bots])
        a_pos = np.array([b.position for b in a_bots])
        for i in range(len(b_bots)):
            for j in range(i+1, len(b_bots)):
                if np.linalg.norm(b_pos[i] - b_pos[j]) < thresh:
                    # any Type A bridges both?
                    di = np.linalg.norm(a_pos - b_pos[i], axis=1)
                    dj = np.linalg.norm(a_pos - b_pos[j], axis=1)
                    if np.any((di < self.target_spacing) & (dj < self.target_spacing)):
                        return 1.0
        return 0.0

    def compute_formation_reward(self):
        return self._fast_formation_reward()

    def get_metrics(self, r_form=None, r_struct=None, r_energy=None) -> dict:
        if r_form is None: r_form = self._fast_formation_reward()
        if r_struct is None: r_struct = self._fast_structure_bonus()
        dag_nodes = [len(b.dag_shard.deposits) for b in self.bots]
        return {
            'formation_error': abs(r_form),
            'dag_coverage': float(np.mean([n > 5 for n in dag_nodes])),
            'dag_nodes_mean': float(np.mean(dag_nodes)),
            'structure_detected': r_struct > 0,
            'timestep': self.timestep,
            'r_form': r_form,
            'r_struct': r_struct,
            'r_energy': r_energy or 0.0,
        }
