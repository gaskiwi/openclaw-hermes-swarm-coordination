"""
Evolutionary Strategy (ES) trainer for the swarm policy.
Simple OpenAI ES: perturb weights, evaluate population, update.
"""
import numpy as np
import time
from environment import SwarmEnv
from policy import GNNPolicy


class ESTrainer:
    def __init__(self, env: SwarmEnv, policy: GNNPolicy,
                 population_size: int = 16, sigma: float = 0.05,
                 lr: float = 0.02, seed: int = 0):
        self.env = env
        self.policy = policy
        self.pop_size = population_size
        self.sigma = sigma
        self.lr = lr
        self.rng = np.random.RandomState(seed)
        self.best_reward = -1e9
        self.history = []

    def evaluate(self, weights: np.ndarray, n_steps: int = 200) -> dict:
        self.policy.set_weights(weights)
        obs_dict = self.env.reset()
        total_reward = 0.0
        formation_errors = []
        structure_count = 0

        for t in range(n_steps):
            actions_dict = {}
            for bot in self.env.bots:
                obs = obs_dict[bot.bot_id]
                if bot.bot_type == 'A':
                    actions_dict[bot.bot_id] = self.policy.forward_type_a(obs)
                else:
                    actions_dict[bot.bot_id] = self.policy.forward_type_b(obs)

            obs_dict, reward_dict, done, info = self.env.step(actions_dict)
            r = list(reward_dict.values())[0]
            total_reward += r
            formation_errors.append(info['formation_error'])
            if info['structure_detected']:
                structure_count += 1
            if done:
                break

        return {
            'total_reward': total_reward / n_steps,
            'formation_error': np.mean(formation_errors),
            'structure_freq': structure_count / n_steps,
            'dag_coverage': info['dag_coverage'],
        }

    def train_step(self) -> dict:
        base_w = self.policy.get_weights()
        n = len(base_w)

        # Antithetic sampling: pop_size/2 pairs
        half = self.pop_size // 2
        noises = [self.rng.randn(n) for _ in range(half)]
        candidates = []
        for noise in noises:
            candidates.append((base_w + self.sigma * noise, noise))
            candidates.append((base_w - self.sigma * noise, -noise))

        rewards = []
        for weights, _ in candidates:
            res = self.evaluate(weights)
            rewards.append(res['total_reward'])

        rewards = np.array(rewards)
        # Rank normalization
        ranked = np.argsort(np.argsort(rewards)).astype(float)
        ranked = (ranked - ranked.mean()) / (ranked.std() + 1e-8)

        # ES gradient estimate
        gradient = np.zeros(n)
        for (_, noise), r_rank in zip(candidates, ranked):
            gradient += r_rank * noise
        gradient /= (len(candidates) * self.sigma)

        # Update
        new_w = base_w + self.lr * gradient
        self.policy.set_weights(new_w)

        # Evaluate best
        best_eval = self.evaluate(new_w)
        return best_eval

    def train(self, n_steps: int = 30, log_every: int = 5) -> list:
        history = []
        t0 = time.time()
        print(f"{'Step':>5} {'Reward':>10} {'FormErr':>10} "
              f"{'StructFreq':>12} {'DAGCov':>8} {'Time':>6}")
        print("-" * 60)

        for step in range(n_steps):
            result = self.train_step()
            record = {
                'step': step,
                'reward': result['total_reward'],
                'formation_error': result['formation_error'],
                'structure_freq': result['structure_freq'],
                'dag_coverage': result['dag_coverage'],
                'elapsed': time.time() - t0,
            }
            history.append(record)
            if step % log_every == 0 or step == n_steps - 1:
                print(f"{step:>5} {result['total_reward']:>10.4f} "
                      f"{result['formation_error']:>10.4f} "
                      f"{result['structure_freq']:>12.4f} "
                      f"{result['dag_coverage']:>8.3f} "
                      f"{time.time()-t0:>5.1f}s")

        return history
