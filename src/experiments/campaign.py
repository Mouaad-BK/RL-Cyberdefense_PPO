"""
campaign.py: run all trainings (8 configs x 5 seeds x 2 noise levels).
Usage: python -m experiments.campaign 0   -> noise 15% only
       python -m experiments.campaign 1   -> noise 40% only
       python -m experiments.campaign     -> both
"""

import itertools
import os
import sys

from core import config
from ppo.train import train_one


def run_campaign(parts):
    all_noises = [config.FALSE_ALERT_NOMINAL, config.FALSE_ALERT_HIGH]
    noises = [all_noises[i] for i in parts]
    switches = list(itertools.product([False, True], repeat=3))

    total = len(noises) * len(switches) * len(config.SEEDS)
    count = 0

    for noise in noises:
        for lstm, entropy, history in switches:
            for seed in config.SEEDS:
                count += 1
                name = f"lstm{int(lstm)}_ent{int(entropy)}_hist{int(history)}_noise{noise}_seed{seed}"

                if os.path.exists(f"{config.RESULTS_RAW}/{name}.csv"):
                    print(f"[{count}/{total}] skip {name}")
                    continue

                print(f"[{count}/{total}] train {name}")
                train_one(lstm, entropy, history, noise, seed)


if __name__ == "__main__":
    parts = [int(a) for a in sys.argv[1:]] or [0, 1]
    run_campaign(parts)