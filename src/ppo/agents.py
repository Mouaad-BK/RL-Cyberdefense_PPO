"""
agents.py: builds the PPO agent (8 variants from 3 on/off switches).
"""

from stable_baselines3 import PPO                                          # base algorithm
from sb3_contrib import RecurrentPPO                                       # extension a: LSTM (memory)
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack    # extension c: alert history

from core import config
from core.env import CyberEnv


def make_agent(lstm, entropy, history, noise, seed):
    """Build one PPO variant from 3 on/off switches."""

    # the game, wrapped so SB3 can use it
    env = DummyVecEnv([lambda: CyberEnv(false_alert_rate=noise)])
    env.seed(seed)

    # extension c: stack the last 4 alerts (or 1 = no history)
    n_stack = config.FRAME_STACK_ON if history else config.FRAME_STACK_OFF
    if n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)

    # extension b: entropy bonus (0.0 = off, 0.01 = on)
    ent_coef = config.ENT_COEF_ON if entropy else config.ENT_COEF_OFF

    # extension a: LSTM (RecurrentPPO) or plain PPO
    algo = RecurrentPPO if lstm else PPO
    policy = "MlpLstmPolicy" if lstm else "MlpPolicy"

    # same hyperparameters for all 8 variants
    return algo(
        policy,
        env,
        learning_rate=config.LEARNING_RATE,
        gamma=config.GAMMA,
        n_steps=config.N_STEPS,
        batch_size=config.BATCH_SIZE,
        ent_coef=ent_coef,
        seed=seed,
        verbose=0,
    )