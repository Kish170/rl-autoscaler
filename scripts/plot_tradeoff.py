"""Plot the cost-versus-lateness trade-off of every policy across its settings

    * Oracle (free, and limited to one replica per decision like the RL agents, dashed) and the RL agents: one point
      per SLO weight, joined in weight order
    * Tuned HPA: one point per target its tuning searched, joined in target order
    * Static fleets, the default and tuned HPA, and each policy's headline point are marked and labelled
    * Compares policies across their whole range of settings rather than at one chosen point

Usage:
    * python scripts/plot_tradeoff.py
    * python scripts/plot_tradeoff.py --results results/eval_cold300.csv

Notes:
    * Reads an evaluate.py results CSV (default results/eval.csv, the test days) and writes
      results/figures/tradeoff_<results name>.png
    * Each RL point is its seeds' mean, each seed first averaged over the days; seeds are drawn faintly behind it
    * Violations are on a log scale, floored at 0.01% so a policy with none still appears
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from autoscaler import calibration
from autoscaler.evaluation import HPA_CURVE

REPO = Path(__file__).resolve().parents[1]
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
# categorical slots in fixed order: oracle, HPA, PPO, Q-learning, static
SERIES = {"oracle": ("#257de0", "o", "oracle"), "oracle_pm1": ("#257de0", "o", "oracle, one replica per decision"),
          HPA_CURVE: ("#f47230", "s", "tuned HPA, by target"), "ppo": ("#00b894", "^", "PPO"),
          "qlearning": ("#f2a600", "D", "Q-learning")}
# the one-replica oracle shares the oracle's hue: a dashed line and hollow markers tell them apart
DASHED = {"oracle_pm1"}
# (offset in points, alignment); the one-replica oracle's headline sits on or beside the oracle's, so its label
# goes on the other side
HEADLINE_LABELS_PT = {"oracle_pm1": ((-10, 8), "right")}
DEFAULT_HEADLINE_LABEL_PT = ((8, -14), "left")
STATIC_COLOR = "#ee7fac"
# static peak always sits right of static best, often at the same height, so best's label goes below-left
STATIC_LABELS_PT = {"static_avg": ((8, 4), "left"), "static_best": ((-8, -14), "right"),
                    "static_peak": ((8, 4), "left")}
VIOLATION_FLOOR_PCT = 0.01


def per_seed_points(rows: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Each (setting, seed) averaged over the days, with the violation rate in percent"""
    per_seed = rows.groupby([setting, "seed"], dropna=False)[["slo_violation_rate", "replica_minutes"]].mean()
    return per_seed.assign(viol_pct=100 * per_seed.slo_violation_rate).reset_index()


def floored(viol_pct: pd.Series) -> pd.Series:
    """Violation percentages raised to the floor, for drawing only, so zero still shows on the log scale"""
    return viol_pct.clip(lower=VIOLATION_FLOOR_PCT)


def plot_family(ax, rows: pd.DataFrame, family: str, setting: str, headline_weight: float | None):
    """One line through a family's settings (mean over seeds), its seeds faintly behind, its headline ringed"""
    color, marker, label = SERIES[family]
    seeds = per_seed_points(rows[rows.family == family], setting)
    if seeds.seed.notna().any():
        ax.scatter(seeds.replica_minutes, floored(seeds.viol_pct), color=color, marker=marker, s=18, alpha=0.25,
                   linewidths=0)
    points = seeds.groupby(setting)[["replica_minutes", "viol_pct"]].mean().sort_index()
    dashed = family in DASHED
    ax.plot(points.replica_minutes, floored(points.viol_pct), color=color, linewidth=2, marker=marker, markersize=8,
            linestyle="--" if dashed else "-", markerfacecolor=SURFACE if dashed else color,
            markeredgecolor=color if dashed else SURFACE, markeredgewidth=2, label=label)
    if headline_weight is not None:
        if headline_weight not in points.index:
            print(f"warning: {family}'s headline weight {headline_weight:g} is not in these results")
            return
        x, y = points.loc[headline_weight].replica_minutes, floored(points.viol_pct).loc[headline_weight]
        ax.scatter([x], [y], s=260, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=5)
        offset_pt, align = HEADLINE_LABELS_PT.get(family, DEFAULT_HEADLINE_LABEL_PT)
        ax.annotate(f"{label} headline (λ={headline_weight:g})", (x, y), xytext=offset_pt, textcoords="offset points",
                    fontsize=8, color=INK, ha=align)


def plot_point(ax, rows: pd.DataFrame, family: str, color: str, marker: str, label: str, edge: str = SURFACE,
               label_pt: tuple[tuple[int, int], str] = ((8, 4), "left")):
    """One labelled marker for a policy with a single setting"""
    point = per_seed_points(rows[rows.family == family], "family")
    if point.empty:
        return
    x, y = point.replica_minutes.iloc[0], floored(point.viol_pct).iloc[0]
    ax.scatter([x], [y], color=color, marker=marker, s=150, edgecolors=edge, linewidths=1.5, zorder=6)
    offset_pt, align = label_pt
    ax.annotate(label, (x, y), xytext=offset_pt, textcoords="offset points", fontsize=8, color=INK, ha=align)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(REPO / "results" / "eval.csv"))
    args = parser.parse_args()
    results = Path(args.results)
    rows = pd.read_csv(results)
    headline = calibration.load().get("headline", {}).get("slo_weights", {})

    fig, ax = plt.subplots(figsize=(8, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for family in ("oracle", "oracle_pm1", "ppo", "qlearning"):
        if family in set(rows.family):
            plot_family(ax, rows, family, "slo_weight", headline.get(family))
    if HPA_CURVE in set(rows.family):
        plot_family(ax, rows, HPA_CURVE, "hpa_target", None)
    # these sit on or beside the HPA curve, so an ink outline keeps them visible on top of it
    plot_point(ax, rows, "hpa_default", SERIES[HPA_CURVE][0], "P", "default HPA", edge=INK)
    plot_point(ax, rows, "hpa_tuned", SERIES[HPA_CURVE][0], "*", "tuned HPA", edge=INK)
    plot_point(ax, rows, "hpa_tuned_pm1", SERIES[HPA_CURVE][0], "v", "tuned HPA, one replica per decision", edge=INK)
    for name in ("static_avg", "static_best", "static_peak"):
        plot_point(ax, rows, name, STATIC_COLOR, "X", name.replace("_", " "), label_pt=STATIC_LABELS_PT[name])

    ax.set_yscale("log")
    ax.set_xlabel("replica-minutes per day (cost)", color=INK_MUTED)
    ax.set_ylabel("requests late (%, log scale)", color=INK_MUTED)
    days = sorted(rows.day.unique())
    setup = f"{rows.trace.iloc[0]} trace, day{'s' if len(days) > 1 else ''} {', '.join(str(day) for day in days)}"
    setup += f", {rows.cold_start_s.iloc[0]:g} s cold start, service time x{rows.time_scale.iloc[0]:g}"
    ax.set_title(f"Cost vs lateness across settings ({setup})", loc="left", color=INK, fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    # below the axes, so it never covers points that land in a corner
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    out = REPO / "results" / "figures" / f"tradeoff_{results.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
