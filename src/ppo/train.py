"""
train.py: train one agent (one config, one seed) and save the results.
"""

import os
import numpy as np
import pandas as pd

from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from core import config
from core.env import CyberEnv
from ppo.agents import make_agent


def evaluate_agent(model, noise, history, n_episodes=config.N_EVAL_EPISODES):
    """Play n_episodes on a separate game, no exploration. Return mean score."""
    env = DummyVecEnv([lambda: CyberEnv(false_alert_rate=noise)])
    env.seed(10_000)                                  # different from training seeds
    if history:
        env = VecFrameStack(env, n_stack=config.FRAME_STACK_ON)

    scores = []
    for _ in range(n_episodes):
        obs = env.reset()
        state = None                                  # LSTM memory (None at start)
        start = np.ones((1,), dtype=bool)             # "new episode" flag for the LSTM
        total, done = 0, False
        while not done:
            action, state = model.predict(
                obs, state=state, episode_start=start, deterministic=True
            )
            obs, reward, done_arr, _ = env.step(action)
            start = done_arr
            total += reward[0]
            done = done_arr[0]
        scores.append(total)
    return np.mean(scores)


def train_one(lstm, entropy, history, noise, seed,
              total_steps=config.TOTAL_STEPS,
              eval_every=config.EVAL_EVERY,
              n_eval_episodes=config.N_EVAL_EPISODES,
              raw_dir=config.RESULTS_RAW,
              models_dir=config.RESULTS_MODELS,
              progress=None):
    """
    Train one config on one seed. Save the curve (CSV) and the model.
    Defaults come from config.py, so campaign.py works unchanged.
    progress: optional function(steps_done, total_steps), used by the app.
    """
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    model = make_agent(lstm, entropy, history, noise, seed)

    rows = []
    steps_done = 0
    while steps_done < total_steps:
        model.learn(eval_every, reset_num_timesteps=False)
        steps_done += eval_every
        score = evaluate_agent(model, noise, history, n_eval_episodes)
        rows.append({"steps": steps_done, "score": score})
        if progress:
            progress(steps_done, total_steps)

    name = f"lstm{int(lstm)}_ent{int(entropy)}_hist{int(history)}_noise{noise}_seed{seed}"
    pd.DataFrame(rows).to_csv(f"{raw_dir}/{name}.csv", index=False)
    model.save(f"{models_dir}/{name}")
    return rows


# quick test: 1 config, 1 seed
if __name__ == "__main__":
    rows = train_one(lstm=False, entropy=False, history=False,
                     noise=config.FALSE_ALERT_NOMINAL, seed=0,
                     total_steps=5_120, eval_every=2_560, n_eval_episodes=2,
                     raw_dir=os.path.join(config.ROOT, "results", "custom", "raw"),
                     models_dir=os.path.join(config.ROOT, "results", "custom", "models"))
    print(rows)