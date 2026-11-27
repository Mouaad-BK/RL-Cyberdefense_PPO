"""
app.py: Streamlit app (home page with 2 cards: Analysis / Run a model).
Run with: uv run streamlit run app.py
"""

import glob
import os
import sys

import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# make "core" and "ppo" importable (they live in src/)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from core import config

st.set_page_config(page_title="Cyberdefense RL (PPO)", page_icon="🛡️", layout="wide")

# -------------------------------------------------------------
# STYLE: one fixed look for the whole project
# -------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 20% 0%, #1e293b 0%, #0b1120 60%);
    }
    .block-container {padding-top: 2.5rem; padding-bottom: 2rem; max-width: 100%;}
    header[data-testid="stHeader"] {background: transparent;}

    .hero {
        padding: 2.8rem 3rem; border-radius: 18px; margin-bottom: 2.5rem;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        border: 1px solid rgba(255,255,255,.08);
        text-align: center; color: white;
    }
    .hero h1 {font-size: 3rem; margin: 0 0 .6rem 0; color: white;}
    .hero p  {font-size: 1.2rem; margin: 0; opacity: .85;}

    .card {
        padding: 2.2rem 2rem; border-radius: 16px; min-height: 200px;
        text-align: center; color: white;
        border: 1px solid rgba(255,255,255,.12);
        box-shadow: 0 8px 24px rgba(0,0,0,.35);
    }
    .card h2 {margin: 0 0 .8rem 0; font-size: 1.8rem; color: white;}
    .card p  {font-size: 1.1rem; margin: 0; color: rgba(255,255,255,.88);}
    .card-a {background: linear-gradient(145deg, #134e4a 0%, #0f766e 100%);}
    .card-b {background: linear-gradient(145deg, #4c1d95 0%, #7c3aed 100%);}

    .stButton > button {
        width: 100%; height: 3.2rem; font-size: 1.05rem; font-weight: 600;
        border-radius: 12px; color: white; border: 1px solid rgba(255,255,255,.25);
        background: rgba(255,255,255,.08); margin-top: .6rem;
    }
    .stButton > button:hover {
        background: rgba(255,255,255,.18); border-color: rgba(255,255,255,.5); color: white;
    }

    /* page title, centered */
    .page-title {text-align: center; font-size: 2rem; font-weight: 700; margin: 0; padding-top: .4rem;}

    /* KPI cards */
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12);
        border-radius: 14px; padding: 1.2rem 1rem; text-align: center;
    }
    div[data-testid="stMetric"] > div {justify-content: center;}
    div[data-testid="stMetricLabel"] {justify-content: center;}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# remember which page we are on (Streamlit reruns the script at every click)
if "page" not in st.session_state:
    st.session_state.page = "home"


def go(name):
    st.session_state.page = name


def reload_data():
    load_results.clear()


def top_bar(title, with_reload=False):
    """Same header on every page: back button, centered title, reload."""
    c1, c2, c3 = st.columns([1.2, 10, 1.2])
    c1.button("← Home", on_click=go, args=("home",), use_container_width=True)
    c2.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    if with_reload:
        c3.button("Reload", on_click=reload_data, use_container_width=True)
    st.divider()


# -------------------------------------------------------------
# DATA
# -------------------------------------------------------------
COMPONENTS = {"LSTM": "lstm", "Entropy": "entropy", "History": "history"}


@st.cache_data
def load_results():
    """Read every CSV in results/raw into one table."""
    frames = []
    for path in glob.glob(os.path.join(config.RESULTS_RAW, "*.csv")):
        name = os.path.basename(path).replace(".csv", "")
        parts = name.split("_")        # lstm0, ent0, hist0, noise0.15, seed0
        df = pd.read_csv(path)
        df["lstm"] = int(parts[0][-1])
        df["entropy"] = int(parts[1][-1])
        df["history"] = int(parts[2][-1])
        df["noise"] = float(parts[3].replace("noise", ""))
        df["seed"] = int(parts[4].replace("seed", ""))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def config_name(lstm, entropy, history):
    """Readable name of a configuration."""
    parts = []
    if lstm:
        parts.append("LSTM")
    if entropy:
        parts.append("Entropy")
    if history:
        parts.append("History")
    return " + ".join(parts) if parts else "PPO (base)"


def last_points(df):
    """Keep only the last point (final score) of each run."""
    keys = ["lstm", "entropy", "history", "noise", "seed"]
    return df.loc[df.groupby(keys)["steps"].idxmax()]


def bootstrap_ci(values, n_boot=2000, seed=0):
    """95% confidence interval of the mean (bootstrap, fixed seed)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def final_scores(last, noise):
    """Final score of each config at this noise: mean, 95% CI and number of seeds."""
    last = last[last["noise"] == noise]
    rows = []
    for (a, b, c), g in last.groupby(["lstm", "entropy", "history"]):
        low, high = bootstrap_ci(g["score"].values)
        rows.append({
            "lstm": a, "entropy": b, "history": c,
            "config": config_name(a, b, c),
            "score": g["score"].mean(),
            "ci_low": low, "ci_high": high,
            "seeds": len(g),
        })
    return pd.DataFrame(rows)


def mean_curves(df, noise):
    """For each config: mean of the score at each step, over the seeds."""
    df = df[df["noise"] == noise].copy()
    df["config"] = [config_name(a, b, c) for a, b, c in
                    zip(df["lstm"], df["entropy"], df["history"])]
    return df.groupby(["config", "steps"])["score"].agg(["mean", "std"]).reset_index()


def component_effect(last, component, noise, only_base, n_boot=2000, seed=0):
    """
    Effect of one component = mean(with) - mean(without), plus a 95% bootstrap CI.
    only_base=False: 4 configs with the component vs 4 without.
    only_base=True : PPO + component alone vs PPO base.
    Returns (effect, ci_low, ci_high); NaN if there is not enough data.
    """
    d = last[last["noise"] == noise]
    others = [c for c in COMPONENTS.values() if c != component]

    if only_base:
        base_mask = (d[others[0]] == 0) & (d[others[1]] == 0)
        with_c = d[(d[component] == 1) & base_mask]["score"].values
        without_c = d[(d[component] == 0) & base_mask]["score"].values
    else:
        with_c = d[d[component] == 1]["score"].values
        without_c = d[d[component] == 0]["score"].values

    if len(with_c) < 2 or len(without_c) < 2:
        return np.nan, np.nan, np.nan

    effect = with_c.mean() - without_c.mean()
    rng = np.random.default_rng(seed)
    m_with = rng.choice(with_c, size=(n_boot, len(with_c)), replace=True).mean(axis=1)
    m_without = rng.choice(without_c, size=(n_boot, len(without_c)), replace=True).mean(axis=1)
    diff = m_with - m_without
    return effect, np.percentile(diff, 2.5), np.percentile(diff, 97.5)


def effect_figure(last, component, only_base):
    """Bar chart: effect of the component at 15% and 40% noise, with 95% CI."""
    labels = ["15%", "40%"]
    noises = [config.FALSE_ALERT_NOMINAL, config.FALSE_ALERT_HIGH]
    effects, lows, highs = [], [], []
    for n in noises:
        e, lo, hi = component_effect(last, component, n, only_base)
        effects.append(e)
        lows.append(lo)
        highs.append(hi)

    effects = np.array(effects, dtype=float)
    err_low = np.nan_to_num(effects - np.array(lows, dtype=float))
    err_high = np.nan_to_num(np.array(highs, dtype=float) - effects)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(labels, np.nan_to_num(effects), yerr=[err_low, err_high], capsize=8,
           color=["#14b8a6", "#a78bfa"])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("False alert rate")
    ax.set_ylabel("Effect on score (> 0 : helps)")
    ax.grid(axis="y", alpha=0.3)
    return fig


# -------------------------------------------------------------
# PAGES
# -------------------------------------------------------------
def page_home():
    st.markdown(
        """
        <div class="hero">
            <h1>🛡️ Cyberdefense RL</h1>
            <p>PPO and its 3 extensions (LSTM, entropy, alert history)
            defending a simulated network against a spreading attack.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            <div class="card card-a">
                <h2>Trained models</h2>
                <p>Analyse the models already trained and compare them.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open the results", on_click=go, args=("analysis",))
    with col2:
        st.markdown(
            """
            <div class="card card-b">
                <h2>Run a model</h2>
                <p>Pick a model, train it, and watch it defend the network.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Run a model", on_click=go, args=("run",))


def page_analysis():
    top_bar("Trained models - Analysis", with_reload=True)

    data = load_results()
    if data.empty:
        st.warning("No results found in results/raw yet.")
        return

    last = last_points(data)

    noise_label = st.radio("False alert rate", ["15%", "40%"], horizontal=True)
    noise = config.FALSE_ALERT_NOMINAL if noise_label == "15%" else config.FALSE_ALERT_HIGH

    table = final_scores(last, noise)
    if table.empty:
        st.warning("No results for this noise level yet.")
        return

    best = table.loc[table["score"].idxmax()]      # closest to 0 = best
    worst = table.loc[table["score"].idxmin()]
    base = table[(table["lstm"] == 0) & (table["entropy"] == 0) & (table["history"] == 0)]

    # KPIs (base PPO in the middle)
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    k1.metric("Best config", best["config"])
    k2.metric("Best score", f"{best['score']:.0f}")
    k3.metric("PPO base score", f"{base['score'].iloc[0]:.0f}" if not base.empty else "n/a")
    k4.metric("Worst config", worst["config"])
    k5.metric("Worst score", f"{worst['score']:.0f}")

    st.write("")

    # curves (70%) and final table (30%) side by side
    left, right = st.columns([7, 3], gap="large")

    with left:
        curves = mean_curves(data, noise)
        all_configs = sorted(curves["config"].unique())
        chosen = st.multiselect("Configs to show", all_configs, default=all_configs)

        fig, ax = plt.subplots(figsize=(11, 5))
        for name in chosen:
            c = curves[curves["config"] == name]
            ax.plot(c["steps"], c["mean"], label=name, linewidth=2, marker="o", markersize=4)
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Score")
        if chosen:
            ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Final scores (95% CI)**")
        show = table.sort_values("score", ascending=False).copy()
        show["Final score"] = show["score"].round(0).astype(int)
        show["95% CI"] = [f"[{l:.0f}, {h:.0f}]" if not np.isnan(l) else "n/a"
                          for l, h in zip(show["ci_low"], show["ci_high"])]
        show["Seeds"] = show["seeds"].astype(str) + "/" + str(len(config.SEEDS))
        st.dataframe(
            show[["config", "Final score", "95% CI", "Seeds"]].rename(columns={"config": "Config"}),
            hide_index=True,
            use_container_width=True,
        )

    # ---------- effect of each component (two charts side by side) ----------
    st.divider()
    comp_label = st.radio("Component", list(COMPONENTS.keys()), horizontal=True)
    component = COMPONENTS[comp_label]

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown(f"**Effect of {comp_label}: all other configs (4 vs 4)**")
        fig1 = effect_figure(last, component, only_base=False)
        st.pyplot(fig1)
        plt.close(fig1)
    with g2:
        st.markdown(f"**Effect of {comp_label}: PPO base only (1 vs 1)**")
        fig2 = effect_figure(last, component, only_base=True)
        st.pyplot(fig2)
        plt.close(fig2)


def page_run():
    top_bar("Run a model")

    # ---------- choices ----------
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("**Extensions**")
        lstm = st.checkbox("LSTM")
        entropy = st.checkbox("Entropy")
        history = st.checkbox("History")
    with c2:
        st.markdown("**Environment**")
        noise_label = st.radio("False alert rate", ["15%", "40%"], horizontal=True)
        seed = st.number_input("Seed", min_value=0, max_value=999, value=0, step=1)
    with c3:
        st.markdown("**Training**")
        total_steps = st.number_input("Total actions", min_value=512, max_value=200_000,
                                      value=25_600, step=512)
        eval_every = st.number_input("Evaluate every (must divide Total actions)", min_value=512, max_value=50_000,
                                     value=2_560, step=512)
        n_eval = st.number_input("Evaluation episodes", min_value=1, max_value=50,
                                 value=5, step=1)

    noise = config.FALSE_ALERT_NOMINAL if noise_label == "15%" else config.FALSE_ALERT_HIGH

    if not st.button("Train"):
        return

    from ppo.train import train_one       # imported here so the app opens fast

    bar = st.progress(0.0, text="Training...")

    def update(done, total):
        bar.progress(min(done / total, 1.0), text=f"{done} / {total} actions")

    rows = train_one(
                bool(lstm), bool(entropy), bool(history), noise, int(seed),
        total_steps=int(total_steps), eval_every=int(eval_every), n_eval_episodes=int(n_eval),
        raw_dir=os.path.join(config.ROOT, "results", "custom", "raw"),
        models_dir=os.path.join(config.ROOT, "results", "custom", "models"),
        progress=update,
    )
    bar.empty()

    mine = pd.DataFrame(rows)
    st.metric("Final score", f"{mine['score'].iloc[-1]:.0f}")

    # official mean curve of the same config (if it exists)
    data = load_results()
    official = pd.DataFrame()
    if not data.empty:
        d = data[(data["lstm"] == int(lstm)) & (data["entropy"] == int(entropy))
                 & (data["history"] == int(history)) & (data["noise"] == noise)]
        if not d.empty:
            official = d.groupby("steps")["score"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(mine["steps"], mine["score"], marker="o", linewidth=2, label="Your run")
    if not official.empty:
        ax.plot(official["steps"], official["score"], marker="o", linewidth=2,
                linestyle="--", label="Official mean (same config)")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


pages = {"home": page_home, "analysis": page_analysis, "run": page_run}
pages[st.session_state.page]()