<div align="center">

# 🛡️ Cyberdefense RL

### PPO and its 3 extensions defending a simulated network

Reinforcement Learning Project

**Author:** MOUAAD BOUISHAK

![Python](https://img.shields.io/badge/Python-3.12-blue)
![SB3](https://img.shields.io/badge/Stable--Baselines3-PPO-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

</div>

> The work is strictly defensive and simulated: no real attack code, no test on a real system.

---

## 📑 Contents

1. [Project overview](#1-project-overview)
2. [The environment](#2-the-environment)
3. [The algorithm: PPO](#3-the-algorithm-ppo)
4. [The 3 extensions](#4-the-3-extensions)
5. [Experimental protocol](#5-experimental-protocol)
6. [Project structure](#6-project-structure)
7. [Installation and reproduction](#7-installation-and-reproduction)
8. [The Streamlit app](#8-the-streamlit-app)
9. [Results](#9-results)
10. [Known limitations](#10-known-limitations)
11. [Conclusion](#11-conclusion)
12. [AI assistant disclosure and references](#12-ai-assistant-disclosure-and-references)

---

## 1. Project overview

This project builds a simulated cyberdefense environment and trains a **PPO** agent to protect it. An attack spreads from host to host across a small network, and the agent never sees the real state of the machines: it only receives alerts, which can be wrong. At every step it must decide whether to patch, isolate or restore one host, or to do nothing.

The difficulty is the trade-off between security and cost. Restoring a healthy machine wastes points, while ignoring a real infection lets the attack spread. The more unreliable the alerts are, the harder it becomes to take the right decision.

The project contains:

- a Gymnasium environment with noisy alerts (`src/core/env.py`)
- two non-learning baselines, used as reference points (`src/core/baselines.py`)
- PPO and its **3 extensions** (LSTM, entropy bonus, alert history), which give 8 configurations
- a training campaign at two noise levels, **15%** and **40%** false alerts, with 5 seeds per configuration
- a Streamlit app to explore the results and to train any configuration

## 2. The environment

The environment follows the Gymnasium format (`reset` and `step`), so any Stable-Baselines3 algorithm can play in it. It simulates 8 hosts linked in a fixed graph.

| Element | Definition |
|---|---|
| Hidden state (per PC) | 0 healthy · 1 infected · 2 isolated · 3 patched |
| Observation | 8 noisy alerts (one per PC), each 0 or 1 |
| Actions | 25 discrete: 0 nothing · 1-8 patch · 9-16 isolate · 17-24 restore (PC0 to PC7) |
| Reward | action cost + (-10 × infected PCs), at every action |
| Action costs | patch -1 · isolate -2 · restore -5 · nothing 0 |
| Attack | each infected PC infects each healthy neighbor with probability 0.20 per action |
| Alerts | an infected PC alerts with probability 0.85; a healthy PC raises a false alert with probability 0.15 or 0.40 |
| Episode | 100 actions, then truncation (not a terminal state) |
| Network | chain PC0-PC7 + 4 random links, fixed seed 123 |

The agent sees only the alerts, never the hidden state. An alert on a PC can therefore be a real detection or a false alarm, and the agent has to learn which one is more likely.

The score of an episode is the sum of its 100 rewards. It is always negative, so **closer to 0 is better**. All parameters are in `src/core/config.py`.

## 3. The algorithm: PPO

**PPO** (Proximal Policy Optimization) belongs to the actor-critic family and comes from **Stable-Baselines3**; it is not re-implemented here. Two small neural networks work together. The *actor* gives a probability for each of the 25 actions, and the *critic* estimates how good the current situation is. After a batch of actions, the difference between what happened and what the critic expected (the *advantage*) tells the actor whether an action was better or worse than expected.

What makes PPO stable is the *clipping*: each update is limited, so the policy changes by small steps instead of jumping to a worse behavior.

Plain PPO, without any extension, is configuration 1 of the study. It is the reference against which every extension is measured.

## 4. The 3 extensions

Each extension is a switch added on top of PPO. All three aim at the same problem: one single set of alerts is unreliable, so the agent should use more information to filter false alarms.

| Extension | What it does | Implementation |
|---|---|---|
| **a) LSTM** | the network keeps a memory of the previous alerts | `RecurrentPPO` (sb3-contrib) instead of `PPO` |
| **b) Entropy** | a bonus that pushes the agent to keep trying varied actions | `ent_coef = 0.01` (OFF = 0.0) |
| **c) History** | the agent sees the last 4 alert vectors instead of 1 | `VecFrameStack(n_stack=4)` |

With three ON/OFF switches we get 2 × 2 × 2 = **8 configurations** (a full 2³ ablation), all with identical hyperparameters. This design makes it possible to isolate the effect of each extension and to see whether two extensions work better together.

## 5. Experimental protocol

| Item | Value |
|---|---|
| Configurations | 8 (PPO alone + all combinations of a, b, c) |
| Noise levels | 15% and 40% false alerts |
| Seeds | 5 per configuration and noise level (0 to 4) |
| Total runs | 8 × 2 × 5 = **80** |
| Budget | 25,600 actions per run |
| Evaluation | every 2,560 actions, 5 episodes, no exploration, separate environment with different seeds |
| Hyperparameters | lr 3e-4 · gamma 0.99 · n_steps 512 · batch 64 |
| Statistics | mean over seeds, 95% bootstrap CI (2000 resamples, fixed seed) |

A seed fixes all the randomness of a run (initial weights of the network, first infected PC, spread of the attack, false alerts). Training each configuration with 5 seeds shows whether a result is general or just due to a lucky draw.

**Baselines.** Two simple players, without any learning, are measured on the same evaluation episodes:

- *Random*: picks any of the 25 actions.
- *Restore if alert*: restores the first PC that has an alert, otherwise does nothing.

A trained agent only has value if it beats them.

| Noise | Random | Restore if alert |
|---|---|---|
| 15% | _fill in_ | _fill in_ |
| 40% | _fill in_ | _fill in_ |

## 6. Project structure

```
Cyberdefense_rl_ppo/
├── app.py                  Streamlit app
├── pyproject.toml, uv.lock dependencies (locked)
├── src/
│   ├── core/               config.py · env.py · baselines.py
│   ├── ppo/                agents.py · train.py
│   └── experiments/        campaign.py
├── results/
│   ├── raw/                raw CSV of every run
│   ├── models/             saved models
│   └── custom/             runs launched from the app
└── docs/images/            screenshots
```

`core/` holds the game and the reference players, `ppo/` builds and trains the 8 variants, and `experiments/` runs the whole campaign. Every run writes one CSV file (steps and score) in `results/raw/`, so the raw curves are always available and not only the figures.

## 7. Installation and reproduction

```bash
# 1. install dependencies (exact versions from uv.lock)
uv sync

# 2. baselines (from src/)
cd src
uv run python -m core.baselines

# 3. full campaign: two terminals, one per noise level
uv run python -m experiments.campaign 0     # 15% noise
uv run python -m experiments.campaign 1     # 40% noise

# 4. app (from the project root)
cd ..
uv run streamlit run app.py
```

Finished runs are skipped, so the campaign can be stopped and restarted at any time. Seeds and all parameters are fixed in `config.py`, so the same code gives the same numbers.

## 8. The Streamlit app

The app reads the CSV files of `results/raw/` and has two pages.

### Home page

![Home](docs/images/home.png)

Two entries: the analysis of the trained configurations, and a page to train a configuration of your choice.

### 📊 Trained models: analysis

The noise level (15% or 40%) is chosen at the top of the page, and everything below updates accordingly. The **Reload** button re-reads the CSV files if new runs have finished.

**KPIs.** Five cards summarize the selected noise level: the best configuration and its score, the score of plain PPO in the middle (the reference), and the worst configuration and its score. A score is the final score averaged over the seeds, so the closer to 0, the better.

![KPIs](docs/images/analysis_kpis.png)

**Learning curves and final scores table.** On the left, one curve per configuration shows the mean score over the seeds along training (one point every 2,560 actions). A curve that rises toward 0 means the agent is learning to defend; a flat curve means it is not improving. Configurations can be hidden or shown with the selector above the graph. On the right, the table gives for each configuration the final score, its 95% confidence interval and the number of seeds used. If the intervals of two configurations overlap, the difference between them should not be trusted.

![Curves and table](docs/images/analysis_curves_table.png)

**Effect of each extension.** The selector picks one extension (LSTM, Entropy or History). Each of the two charts shows two bars, one for 15% and one for 40% noise, and the bar is *the mean score with the extension minus the mean score without it*:

- the **left chart** compares all 4 configurations that have the extension with the 4 that do not. It uses the most data, so it is the more reliable one;
- the **right chart** compares only plain PPO with PPO + the extension. It is easier to interpret but uses only one configuration against one, so it varies more.

A bar above 0 means the extension helps; a bar below 0 means it hurts. The black line is the 95% confidence interval: if it crosses 0, the effect cannot be distinguished from chance. Comparing the 15% bar with the 40% bar shows whether an extension becomes more useful when the alerts are less reliable.

![Effect of each extension](docs/images/analysis_effects.png)

### ⚙️ Run a model

This page lets anyone train a configuration of their choice. The settings are:

- the extensions (LSTM, Entropy, History), as check boxes;
- the false alert rate (15% or 40%) and the seed;
- the budget: total actions, evaluation frequency and number of evaluation episodes. Total actions must be a multiple of the evaluation frequency. The default values are those of the official campaign.

![Run: settings](docs/images/run_settings.png)

After a click on **Train**, a progress bar is shown, then the final score and a graph with two curves: the run just trained, and the official mean of the same configuration at the same noise level (dashed). The two curves are only directly comparable when the budget is the same as in the campaign. Runs launched from the app are saved in `results/custom/` and never mixed with the official ones in `results/raw/`.

![Run: result](docs/images/run_result.png)

## 9. Results

_Fill in after the analysis: best configuration at each noise level, effect of each extension with its confidence interval, comparison between 15% and 40%, and comparison with the baselines._

## 10. Known limitations

- The training budget is short and there are only 5 seeds, so small differences between configurations can be hidden by the variability between seeds.
- The study uses a single fixed network of 8 hosts.
- Each point of a curve is evaluated on only 5 episodes, so curves are noisy.
- The LSTM variants are slower to train and may need a larger budget than the other configurations to converge.

## 11. Conclusion

This project delivers a complete and reproducible pipeline: a noisy cyberdefense environment, reference baselines, PPO with three switchable extensions, a full 2³ ablation at two noise levels, raw results saved for every run, and an app to explore them.

The experiments make it possible to answer three practical questions: does PPO beat the simple rules, which extensions improve it, and do they keep helping when 40% of the alerts are false. The answers are summarized in the Results section, and they should be read together with the confidence intervals, since with few seeds a difference that is not clearly outside the interval is not a proven one.

Beyond the numbers, the main lesson is methodological: in reinforcement learning a single run proves very little, so identical hyperparameters, fixed seeds, several runs per configuration and honest statistics matter as much as the algorithm itself.

## 12. AI assistant disclosure and references

An AI assistant (Claude) helped design and write the code; every line was reviewed and can be explained by the authors.