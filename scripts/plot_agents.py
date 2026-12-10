"""Plot the RL agents' figures from the training outputs in results/

Figures (written to results/figures as PNG):
    * qlearning_curve_lam<lambda>.png: Q-learning return per episode, one thin line per seed (10-episode rolling mean) and their mean
    * ppo_curve_lam<lambda>.png: PPO validation-day return per evaluation, one thin line per seed and their mean
    * qlearning_action_map_lam<lambda>_seed<seed>.png: greedy action per state with no replica warming, rows = prefill busy level, panels = time of day
    * qlearning_visits_lam<lambda>_seed<seed>.png: visit counts for the same states, log scale

Usage:
    * python scripts/plot_agents.py --slo-weight 0.1
    * python scripts/plot_agents.py --slo-weight 0.1 --seed 2

Notes:
    * Reads the files written by train_qlearning.py and train_ppo.py; missing agents are skipped with a message
    * Unvisited states are hatched in the action map; they hold at evaluation
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from agents.qlearning import BUSY_EDGES, N_TIME_BUCKETS, QLearningAgent, QLearningConfig
from autoscaler.config import SimConfig

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
SEED_LINE = "#86b6ef"
MEAN_LINE = "#1c5cab"
# diverging: remove (red) / hold (neutral gray) / add (blue)
ACTION_COLORS = ("#e34948", "#d4d3cd", "#2a78d6")
ACTION_MARKS = ("−", "=", "+")
BACKLOG_LABELS = ("0", "≤¼T", "≤½T", "≤T", ">T")
BUSY_LABELS = (f"busy ≤ {BUSY_EDGES[0]:g}", *(f"busy {lo:g}-{hi:g}" for lo, hi in zip(BUSY_EDGES, BUSY_EDGES[1:])),
               f"busy > {BUSY_EDGES[-1]:g}")


def style(ax, title: str, xlabel: str, ylabel: str):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_curves(curves: dict[int, pd.DataFrame], x: str, y: str, title: str, xlabel: str, out: Path):
    """One thin line per seed and a darker mean over seeds (on the x values every seed shares)"""
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
    for df in curves.values():
        ax.plot(df[x], df[y], color=SEED_LINE, linewidth=1.2)
    joined = pd.concat([df.set_index(x)[y] for df in curves.values()], axis=1, join="inner")
    ax.plot(joined.index, joined.mean(axis=1), color=MEAN_LINE, linewidth=2.2)
    style(ax, title, xlabel, "return (higher is better)")
    ax.legend(handles=[Line2D([], [], color=SEED_LINE, linewidth=1.2, label="one seed"),
                       Line2D([], [], color=MEAN_LINE, linewidth=2.2, label=f"mean of {len(curves)}")],
              frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def load_qlearning(stem: Path) -> QLearningAgent:
    """Rebuild the agent with the settings it was trained with, then load its table"""
    cfg = json.loads(Path(f"{stem}_config.json").read_text())
    sim = SimConfig(max_replicas=cfg["env"]["sim"]["max_replicas"], slo_ttft_s=cfg["env"]["sim"]["slo_ttft_s"])
    agent = QLearningAgent(sim, QLearningConfig(**cfg["qlearning"]))
    agent.load(stem)
    return agent


def state_grids(agent: QLearningAgent, busy: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedy action and visit count per (time bucket, warm replicas, backlog bin) at one busy level with no replica warming;
    action -1 = unvisited"""
    n_backlog, n_warm = agent.state_shape[0], agent.state_shape[1]
    actions = np.full((N_TIME_BUCKETS, n_warm, n_backlog), -1)
    visits = np.zeros((N_TIME_BUCKETS, n_warm, n_backlog), dtype=np.int64)
    for t in range(N_TIME_BUCKETS):
        for w in range(n_warm):
            for b in range(n_backlog):
                s = int(np.ravel_multi_index((b, w, t, 0, busy), agent.state_shape))
                visits[t, w, b] = agent.visits[s].sum()
                if visits[t, w, b]:
                    actions[t, w, b] = agent.greedy_action(s)
    return actions, visits


def panel_axes(ax, n_warm: int, show_y: bool):
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(-0.5, len(BACKLOG_LABELS)), minor=True)
    ax.set_yticks(np.arange(-0.5, n_warm), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(len(BACKLOG_LABELS)), BACKLOG_LABELS, fontsize=7, color=INK_MUTED)
    ax.set_yticks(range(0, n_warm, 2))
    ax.tick_params(axis="y", labelsize=7, colors=INK_MUTED, labelleft=show_y)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_action_map(agent: QLearningAgent, title: str, out: Path):
    n_warm = agent.state_shape[1]
    fig, axes = plt.subplots(len(BUSY_LABELS), N_TIME_BUCKETS, figsize=(13, 14), facecolor=SURFACE, sharey=True)
    cmap = ListedColormap(ACTION_COLORS)
    hours = 24 // N_TIME_BUCKETS
    for row, busy_label in enumerate(BUSY_LABELS):
        actions, _ = state_grids(agent, busy=row)
        for t in range(N_TIME_BUCKETS):
            ax = axes[row, t]
            ax.set_facecolor(SURFACE)
            ax.imshow(np.ma.masked_less(actions[t], 0), cmap=cmap, vmin=0, vmax=2, origin="lower", aspect="auto")
            for w in range(n_warm):
                for b in range(len(BACKLOG_LABELS)):
                    a = actions[t, w, b]
                    if a < 0:
                        ax.add_patch(Rectangle((b - 0.5, w - 0.5), 1, 1, facecolor=SURFACE, edgecolor=GRID,
                                               hatch="////", linewidth=0))
                    else:
                        ax.text(b, w, ACTION_MARKS[a], ha="center", va="center", fontsize=7, color=INK)
            panel_axes(ax, n_warm, show_y=(t == 0))
            ax.set_title(f"{t * hours:02d}–{(t + 1) * hours:02d} UTC", fontsize=9, color=INK)
        axes[row, 0].set_ylabel(f"{busy_label}\nwarm replicas", color=INK_MUTED)
    fig.supxlabel("prefill backlog (T = TTFT SLO)", color=INK_MUTED)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    legend = [Patch(facecolor=c, label=f"{m}  {name}") for c, m, name in zip(ACTION_COLORS, ACTION_MARKS, ("remove", "hold", "add"))]
    legend.append(Patch(facecolor=SURFACE, edgecolor=GRID, hatch="////", label="never visited (holds)"))
    fig.legend(handles=legend, loc="upper right", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_visits(agent: QLearningAgent, title: str, out: Path):
    n_warm = agent.state_shape[1]
    grids = [state_grids(agent, busy=row)[1] for row in range(len(BUSY_LABELS))]
    top = max(int(g.max()) for g in grids)
    if top == 0:
        print(f"no visits recorded, skipping {out.name}")
        return
    fig, axes = plt.subplots(len(BUSY_LABELS), N_TIME_BUCKETS, figsize=(14.5, 14), facecolor=SURFACE, sharey=True)
    cmap = plt.get_cmap("Blues").with_extremes(bad=SURFACE)
    norm = LogNorm(vmin=1, vmax=max(top, 2))
    hours = 24 // N_TIME_BUCKETS
    image = None
    for row, visits in enumerate(grids):
        for t in range(N_TIME_BUCKETS):
            ax = axes[row, t]
            ax.set_facecolor(SURFACE)
            image = ax.imshow(np.ma.masked_equal(visits[t], 0), cmap=cmap, norm=norm, origin="lower", aspect="auto")
            panel_axes(ax, n_warm, show_y=(t == 0))
            ax.set_title(f"{t * hours:02d}–{(t + 1) * hours:02d} UTC", fontsize=9, color=INK)
        axes[row, 0].set_ylabel(f"{BUSY_LABELS[row]}\nwarm replicas", color=INK_MUTED)
    fig.supxlabel("prefill backlog (T = TTFT SLO)", color=INK_MUTED)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    bar = fig.colorbar(image, ax=axes, shrink=0.6, fraction=0.02, pad=0.02, label="visits (log scale)")
    bar.ax.tick_params(colors=INK_MUTED)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_seeds(folder: Path, pattern: str) -> dict[int, pd.DataFrame]:
    """Map seed -> CSV for every file matching pattern (with {seed} as the wildcard)"""
    prefix, suffix = pattern.split("{seed}")
    curves = {}
    for path in sorted(folder.glob(prefix + "*" + suffix)):
        seed = path.name[len(prefix):-len(suffix)]
        if seed.isdigit():
            curves[int(seed)] = pd.read_csv(path)
    return curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slo-weight", type=float, required=True, help="lambda of the runs to plot")
    parser.add_argument("--seed", type=int, default=0, help="seed whose Q-table is drawn")
    args = parser.parse_args()

    results, out = RESULTS, RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    lam = f"{args.slo_weight:g}"

    q_curves = read_seeds(results / "qlearning", f"qlearning_lam{lam}_seed{{seed}}_curve.csv")
    if q_curves:
        smoothed = {s: df.assign(**{"return": df["return"].rolling(10, min_periods=1).mean()}) for s, df in q_curves.items()}
        plot_curves(smoothed, "episode", "return", f"Q-learning training return, λ = {lam} (10-episode rolling mean)",
                    "episode", out / f"qlearning_curve_lam{lam}.png")
    else:
        print(f"no Q-learning curves for lambda {lam} in {results / 'qlearning'}")

    p_curves = read_seeds(results / "ppo", f"ppo_lam{lam}_seed{{seed}}_eval.csv")
    if p_curves:
        plot_curves(p_curves, "timesteps", "eval_return", f"PPO validation-day (day 4) return, λ = {lam}",
                    "training steps", out / f"ppo_curve_lam{lam}.png")
    else:
        print(f"no PPO curves for lambda {lam} in {results / 'ppo'}")

    stem = results / "qlearning" / f"qlearning_lam{lam}_seed{args.seed}"
    if Path(f"{stem}_q.npy").exists():
        agent = load_qlearning(stem)
        name = f"lam{lam}_seed{args.seed}"
        plot_action_map(agent, f"Q-learning greedy action with no replica warming, λ = {lam}, seed {args.seed}",
                        out / f"qlearning_action_map_{name}.png")
        plot_visits(agent, f"Q-learning state visits with no replica warming, λ = {lam}, seed {args.seed}",
                    out / f"qlearning_visits_{name}.png")
    else:
        print(f"no Q-table at {stem}_q.npy")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
