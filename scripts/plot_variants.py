"""Plot each policy's headline lateness and cost across every evaluated setup, side by side

    * One column per setup: the main test days, cold starts of 30 and 300 s, service times x0.75 and x1.25, and
      the conversation trace (transfer)
    * Shows in one figure which conclusions hold when the setup changes (RQ2, RQ3, robustness)

Usage:
    * python scripts/plot_variants.py

Notes:
    * Reads the summary CSV evaluate.py writes for each setup (results/eval*_summary.csv) and skips missing ones
    * Every policy is frozen as chosen on the code trace; only the oracle replans per setup
    * Agents show the mean over training seeds with its 95% interval; the other policies run once
    * An interval reaching below the lowest lateness drawn (0.01%) is clipped there: that end means "could be 0"
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autoscaler.config import SLO_MAX_VIOLATION_RATE

REPO = Path(__file__).resolve().parents[1]
SETUPS = {"eval": "main\n(120 s, x1)", "eval_cold30": "cold start\n30 s", "eval_cold300": "cold start\n300 s",
          "eval_ts0.75": "service\nx0.75", "eval_ts1.25": "service\nx1.25", "eval_conv": "conv trace\n(transfer)"}
# same hues as the trade-off figure
POLICIES = {"oracle": ("#257de0", "o", "oracle"), "hpa_tuned": ("#f47230", "s", "tuned HPA"),
            "ppo": ("#00b894", "^", "PPO"), "qlearning": ("#f2a600", "D", "Q-learning")}
VIOLATION_FLOOR_PCT = 0.01
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"


def load_summaries() -> pd.DataFrame:
    """One row per (setup, policy) with lateness in percent and replica-minutes, plus their intervals"""
    frames = []
    for stem in SETUPS:
        path = REPO / "results" / f"{stem}_summary.csv"
        if not path.exists():
            print(f"skipping {path.name}: run evaluate.py for it first")
            continue
        summary = pd.read_csv(path, index_col=0).reindex(list(POLICIES))
        frames.append(pd.DataFrame({
            "setup": stem, "policy": summary.index, "late_pct": 100 * summary.slo_violation_rate,
            "late_ci_pct": 100 * summary.slo_violation_rate_ci95, "replica_minutes": summary.replica_minutes,
            "replica_minutes_ci": summary.replica_minutes_ci95}))
    return pd.concat(frames, ignore_index=True)


def log_error_bars(y: np.ndarray, err: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Points raised to the floor and (lower, upper) bar lengths that stop at the floor but keep the true top"""
    drawn = np.maximum(y, floor)
    lower = np.minimum(err, drawn - floor).clip(min=0)
    upper = (y + err - drawn).clip(min=0)
    return drawn, np.vstack([lower, upper])


def plot_metric(ax, rows: pd.DataFrame, setups: list[str], value: str, ci: str, floor: float | None):
    """Policies side by side within each setup's column, with interval bars where there are seeds"""
    width = 0.8 / len(POLICIES)
    for i, (policy, (color, marker, label)) in enumerate(POLICIES.items()):
        points = rows[rows.policy == policy].set_index("setup").reindex(setups)
        x = np.arange(len(setups)) - 0.4 + width * (i + 0.5)
        y = points[value].to_numpy(dtype=float)
        err = points[ci].fillna(0).to_numpy(dtype=float)
        if floor is not None:
            # a log axis cannot show 0 or a bar reaching below 0, so both are drawn at the floor
            y, err = log_error_bars(y, err, floor)
        ax.errorbar(x, y, yerr=err, fmt=marker, color=color, markersize=7, markeredgecolor=SURFACE,
                    elinewidth=1.5, capsize=3, label=label)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8, axis="y")
    ax.tick_params(colors=INK_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main():
    rows = load_summaries()
    setups = [stem for stem in SETUPS if stem in set(rows.setup)]
    fig, (ax_late, ax_cost) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, facecolor=SURFACE)
    plot_metric(ax_late, rows, setups, "late_pct", "late_ci_pct", VIOLATION_FLOOR_PCT)
    ax_late.set_yscale("log")
    ax_late.axhline(100 * SLO_MAX_VIOLATION_RATE, color=INK_MUTED, linestyle="--", linewidth=1)
    ax_late.annotate(f"SLO: {SLO_MAX_VIOLATION_RATE:.0%} late", (len(setups) - 0.5, 100 * SLO_MAX_VIOLATION_RATE),
                     xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=INK_MUTED)
    ax_late.set_ylabel("requests late (%, log scale)", color=INK_MUTED)
    plot_metric(ax_cost, rows, setups, "replica_minutes", "replica_minutes_ci", None)
    ax_cost.set_ylabel("replica-minutes per day", color=INK_MUTED)
    ax_cost.set_xticks(range(len(setups)), [SETUPS[stem] for stem in setups])
    for ax in (ax_late, ax_cost):
        style(ax)
        for boundary in np.arange(0.5, len(setups) - 1):
            ax.axvline(boundary, color=GRID, linewidth=0.8)
    ax_late.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, 1.15),
                   ncol=len(POLICIES))
    ax_late.set_title("Headline settings across setups (code test days 5-6; conv weekdays 1-5)", loc="left",
                      color=INK, fontsize=10, pad=30)
    fig.tight_layout()
    out = REPO / "results" / "figures" / "variants.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
