"""
baselines.py: two simple reference players (no learning).
"""

import numpy as np
from core import config
from core.env import CyberEnv

# =============================================================
# POLICY 1: RANDOM POLICY
# Picks any action at random. It ignores the alerts.
# =============================================================
def random_policy(obs, rng):
    """Ignore the alerts and pick any action from 0 to 24."""
    return int(rng.integers(1 + 3 * config.N_HOSTS))

# =============================================================
# POLICY 1: RESTORE IF ALERT
# =============================================================
def restore_policy(obs, rng):
    """Restore the first PC that has an alert. If no alert, do nothing."""
    for pc in range(config.N_HOSTS):
        if obs[pc] == 1:
            return 17 + pc          # restore this PC
    return 0                        # no alert: do nothing

# =============================================================
# EVALUATION: make a policy play and measure its score
# =============================================================
def evaluate_policy(policy, false_alert_rate):
    """Play N_EVAL_EPISODES episodes. Return the mean and std of the total reward."""
    env = CyberEnv(false_alert_rate=false_alert_rate)
    rng = np.random.default_rng(999)         # fixed: same random choices every run
    scores = []

    for episode in range(config.N_EVAL_EPISODES):
        obs, _ = env.reset(seed=1000 + episode)   # same 20 episodes for every policy
        total = 0
        done = False
        while not done:
            action = policy(obs, rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        scores.append(total)

    return np.mean(scores), np.std(scores)


# quick test (you can delete it later)
if __name__ == "__main__":
    for noise in [config.FALSE_ALERT_NOMINAL, config.FALSE_ALERT_HIGH]:
        for name, policy in [("random", random_policy), ("restore", restore_policy)]:
            mean, std = evaluate_policy(policy, noise)
            print(f"noise={noise} | {name}: mean={mean:.0f} std={std:.0f}")
