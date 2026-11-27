"""
config.y : Central settings for the project.
All other files read their parametres from this file.
"""

import os

# -------------------------------------------------------------
# 1. ENVIRONMENT
# -----------------------------------------------------------------------------------
N_HOSTS = 8            # number of hosts in the network
PROPAGATION = 0.20     # once a PC is infected, each of its neighbors has a 20% chance to get infected too, at every action
HORIZON = 100          # the agent has 100 actions, then the episode stops

# -------------------------------------------------------------
# 2. NOISY ALERTS
# -------------------------------------------------------------
DETECTION_RATE = 0.85        # when a PC is infected, it raises an alert 85% of the time
FALSE_ALERT_NOMINAL = 0.15   # when a PC is healthy, it still raises an alert 15% of the time (normal noise)
FALSE_ALERT_HIGH = 0.40      # when a PC is healthy, it still raises an alert 40% of the time (high noise)


# -------------------------------------------------------------
# 3. COSTS (negative rewards)
# -------------------------------------------------------------
COST_PATCH = -1          # each patch action costs the agent 1 point
COST_ISOLATE = -2        # each isolate action costs the agent 2 points
COST_RESTORE = -5        # each restore action costs the agent 5 points
COST_COMPROMISED = -10   # at every action, each infected PC costs the agent 10 points


# -------------------------------------------------------------
# 4. TRAINING (identical for all 8 configurations)
# -------------------------------------------------------------
TOTAL_STEPS = 25_600        # each training run lasts 100,000 actions in total
SEEDS = [0, 1, 2, 3, 4]      # each configuration is trained 5 times, once per seed
N_EVAL_EPISODES = 5      # each evaluation plays 20 episodes with no exploration
EVAL_EVERY = 2_560                  # the agent is evaluated every 10,000 actions (one point on the curve)


# -------------------------------------------------------------
# 5. PPO HYPERPARAMETERS (fixed everywhere)
# -------------------------------------------------------------
LEARNING_RATE = 3e-4     # how big each learning step is (small = slow and stable)
GAMMA = 0.99             # how much the agent cares about future rewards (0.99 = a lot)
N_STEPS = 512            # the agent plays 512 actions, then it learns from them
BATCH_SIZE = 64          # during learning, the 512 actions are split into groups of 64


# -------------------------------------------------------------
# 6. THE 3 EXTENSIONS
# -------------------------------------------------------------
# a) LSTM: no value here, we use RecurrentPPO (an agent with memory) instead of PPO
# b) Entropy bonus: pushes the agent to try different actions
ENT_COEF_OFF = 0.0       # extension b disabled
ENT_COEF_ON = 0.01       # extension b enabled
# c) Alert history: the agent sees the last alerts, not only the current ones
FRAME_STACK_OFF = 1      # extension c disabled: the agent sees only the current alerts
FRAME_STACK_ON = 4       # extension c enabled: the agent sees the last 4 sets of alerts


# -------------------------------------------------------------
# 7. OUTPUT PATHS
# -------------------------------------------------------------
RESULTS_RAW = "results/raw"            # raw CSV files of each training run
RESULTS_MODELS = "results/models"      # saved trained models
RESULTS_FIGURES = "results/figures"    # final curves and tables

# -------------------------------------------------------------
# 7. OUTPUT PATHS
# -------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_RAW = os.path.join(ROOT, "results", "raw")         # raw CSV files of each training run
RESULTS_MODELS = os.path.join(ROOT, "results", "models")   # saved trained models
RESULTS_FIGURES = os.path.join(ROOT, "results", "figures") # final curves and tables