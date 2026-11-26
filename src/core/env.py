"""
env.py: the cyberdefense game the agent plays (built with Gymnasium).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from core import config


class CyberEnv(gym.Env):
    """The game: 8 PCs, an attack spreads, the agent defends."""

    def __init__(self, false_alert_rate=config.FALSE_ALERT_NOMINAL):
        super().__init__()

        # the noise level of this game (15% or 40% false alerts)
        self.false_alert_rate = false_alert_rate

        # the network: a fixed random graph, the same one at every episode
        self.adjacency = self._make_network()

        # actions: 3 types x 8 PCs = 24 actions, plus 1 "do nothing" = 25
        # action 0 = do nothing, then patch PC0..PC7, isolate PC0..PC7, restore PC0..PC7
        self.action_space = spaces.Discrete(1 + 3 * config.N_HOSTS)

        # what the agent sees: one alert (0 or 1) per PC
        self.observation_space = spaces.Box(low=0, high=1, shape=(config.N_HOSTS,), dtype=np.float32)

        # hidden state of each PC: 0 = healthy, 1 = infected, 2 = isolated, 3 = patched
        self.state = np.zeros(config.N_HOSTS, dtype=int)
        self.steps = 0

    def _make_network(self):
        """Build a fixed random network. Returns an 8x8 table of 0/1."""
        rng = np.random.default_rng(123)    # fixed seed: same network every time
        adj = np.zeros((config.N_HOSTS, config.N_HOSTS), dtype=int)

        # first, a chain PC0-PC1-...-PC7 so that every PC is connected
        for i in range(config.N_HOSTS - 1):
            adj[i, i + 1] = 1
            adj[i + 1, i] = 1

        # then, a few extra random links
        for _ in range(4):
            a, b = rng.choice(config.N_HOSTS, size=2, replace=False)
            adj[a, b] = 1
            adj[b, a] = 1

        return adj

    def reset(self, seed=None, options=None):
        """Start a new episode: one random PC is infected."""
        super().reset(seed=seed)

        self.state = np.zeros(config.N_HOSTS, dtype=int)
        first = self.np_random.integers(config.N_HOSTS)    # a random PC
        self.state[first] = 1                              # it is infected
        self.steps = 0

        return self._make_alerts(), {}

    def step(self, action):
        """Play 1 action: the agent acts, the attack spreads, we compute the reward."""
        cost = 0

        # 1. apply the agent's action
        if action != 0:                                  # 0 = do nothing
            kind = (action - 1) // config.N_HOSTS        # 0 = patch, 1 = isolate, 2 = restore
            pc = (action - 1) % config.N_HOSTS           # which PC

            if kind == 0:                                # patch: a healthy PC becomes immune
                cost = config.COST_PATCH
                if self.state[pc] == 0:
                    self.state[pc] = 3
            elif kind == 1:                              # isolate: the PC is cut from the network
                cost = config.COST_ISOLATE
                self.state[pc] = 2
            else:                                        # restore: the PC becomes healthy again
                cost = config.COST_RESTORE
                self.state[pc] = 0

        # 2. the attack spreads: each infected neighbor can infect a healthy PC
        infected = (self.state == 1).astype(int)
        nb_infected_neighbors = self.adjacency @ infected
        for pc in range(config.N_HOSTS):
            if self.state[pc] == 0 and nb_infected_neighbors[pc] > 0:
                # chance to escape every infected neighbor, then take the opposite
                p_infection = 1 - (1 - config.PROPAGATION) ** nb_infected_neighbors[pc]
                if self.np_random.random() < p_infection:
                    self.state[pc] = 1

        # 3. reward: action cost + penalty for every infected PC
        reward = cost + config.COST_COMPROMISED * int(np.sum(self.state == 1))

        # 4. the episode stops after HORIZON actions (truncation, not a real end)
        self.steps += 1
        terminated = False
        truncated = self.steps >= config.HORIZON

        return self._make_alerts(), reward, terminated, truncated, {}

    def _make_alerts(self):
        """Turn the hidden state into noisy alerts (what the agent sees)."""
        alerts = np.zeros(config.N_HOSTS, dtype=np.float32)
        for pc in range(config.N_HOSTS):
            if self.state[pc] == 1:                      # infected: alert most of the time
                chance = config.DETECTION_RATE
            else:                                        # not infected: false alert sometimes
                chance = self.false_alert_rate
            alerts[pc] = self.np_random.random() < chance
        return alerts


#  quick test: play 100 random actions
# if __name__ == "__main__":
#     env = CyberEnv()
#     obs, _ = env.reset(seed=0)
#     total = 0
#     for _ in range(config.HORIZON):
#         obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
#         total += reward
#     print("alerts:", obs, "| hidden state:", env.state, "| total reward:", total)