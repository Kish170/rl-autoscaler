"""Plot one test day hour by hour: traffic, the fleet each policy keeps, and its late requests

    * Replays the heavier test day with the tuned HPA, the oracle and each RL agent at its headline SLO weight
    * Shows what the results tables cannot: the oracle adding replicas ahead of a burst, the HPA reacting after
      it, and how often each agent adjusts the fleet

Usage:
    * python scripts/plot_timeline.py

Notes:
    * Agents are their seed-0 runs, fixed in advance rather than picked for looking typical
    * Writes results/figures/timeline_day<day>.png and the per-interval rows to results/timeline_day<day>.csv
    * Needs the trained headline runs, the headline section of autoscaler/calibration.json and the code
      fixed-fleet cache (for the oracle's plan)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from agents.ppo import PPOAgent
from agents.qlearning import QLearningAgent, QLearningConfig
from autoscaler import calibration
from autoscaler.config import EnvConfig
from autoscaler.env import ACTION_TO_DELTA, AutoscalerEnv
from autoscaler.evaluation import reference_policies, with_slo_weight
from autoscaler.fixed_fleet import calibration_stamp, load_cache, trace_path
from autoscaler.oracle import OraclePolicy, cold_start_intervals, plan_warm_replicas
from autoscaler.trace import load_trace_compact

REPO = Path(__file__).resolve().parents[1]
# day 5 is the heavier test day: static peak is 11% late on it, 1.5% on day 6
TIMELINE_DAY = 5
AGENT_SEED = 0
LATE_WINDOW_INTERVALS = 120  # late requests summed over the past hour, the same window as the worst-hour metric
# a log-like axis, so one policy's burst of tens of thousands does not flatten the others' hundreds
LATE_AXIS_LINEAR_BELOW = 100
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
TRAFFIC_COLOR = "#8b8a85"
# same hues as the trade-off figure
POLICIES = {"oracle": ("#257de0", "oracle"), "hpa_tuned": ("#f47230", "tuned HPA"),
            "ppo": ("#00b894", f"PPO, seed {AGENT_SEED}"), "qlearning": ("#f2a600", f"Q-learning, seed {AGENT_SEED}")}


def record_day(env: AutoscalerEnv, choose_delta, start_s: float) -> pd.DataFrame:
    """Run one day, calling choose_delta(obs, sim) each interval, and keep every interval's fleet and requests"""
    obs, _ = env.reset(options={"start_s": start_s})
    rows = []
    while True:
        obs, _, _, truncated, info = env.apply_delta(choose_delta(obs, env.sim))
        rows.append({key: info[key] for key in ("now_s", "replicas", "warm", "arrivals", "slo_violations")})
        if truncated:
            return pd.DataFrame(rows)


def run_policies(trace, cfg: EnvConfig, start_s: float, headline: dict) -> pd.DataFrame:
    """The day under the tuned HPA, the oracle and each agent, one block of rows per policy"""
    days = {}
    hpa = next(policy for policy in reference_policies(cfg) if policy.name == "hpa_tuned")
    hpa.reset()
    days["hpa_tuned"] = record_day(AutoscalerEnv(trace, cfg), lambda obs, sim: hpa.act(sim), start_s)

    oracle_cfg = with_slo_weight(cfg, headline["oracle"])
    cache = load_cache("code", cfg.sim.service.time_scale)
    violations = cache["violations"][list(cache["days"]).index(TIMELINE_DAY), :cfg.sim.max_replicas, :].T
    plan = plan_warm_replicas(violations, cfg.sim.initial_replicas, cold_start_intervals(cfg.sim), oracle_cfg.reward)
    oracle = OraclePolicy(plan, cold_start_intervals(cfg.sim), "oracle")
    days["oracle"] = record_day(AutoscalerEnv(trace, oracle_cfg), lambda obs, sim: oracle.act(sim), start_s)

    torch.set_num_threads(1)
    for kind in ("ppo", "qlearning"):
        weight = headline[kind]
        agent_cfg = with_slo_weight(cfg, weight)
        env = AutoscalerEnv(trace, agent_cfg)
        stem = REPO / "results" / kind / f"{kind}_lam{weight:g}_seed{AGENT_SEED}"
        if kind == "ppo":
            agent = PPOAgent.load(f"{stem}_best", env)
        else:
            saved = json.loads(Path(f"{stem}_config.json").read_text())
            agent = QLearningAgent(agent_cfg.sim, QLearningConfig(**saved["qlearning"]))
            agent.load(str(stem))
        days[kind] = record_day(env, lambda obs, sim: ACTION_TO_DELTA[int(agent.act(obs))], start_s)
    return pd.concat([rows.assign(policy=name) for name, rows in days.items()], ignore_index=True)


def plot(rows: pd.DataFrame, start_s: float, out: Path, slo_ttft_s: float):
    rows = rows.assign(hour=(rows.now_s - start_s) / 3600)
    fig, (ax_traffic, ax_fleet, ax_late) = plt.subplots(3, 1, figsize=(9, 8), sharex=True, facecolor=SURFACE,
                                                       gridspec_kw={"height_ratios": [1, 2, 1.3]})
    traffic = rows[rows.policy == "hpa_tuned"]
    interval_s = traffic.now_s.diff().median()
    ax_traffic.fill_between(traffic.hour, traffic.arrivals * 60 / interval_s, color=TRAFFIC_COLOR, alpha=0.5,
                            linewidth=0)
    ax_traffic.set_ylabel("requests / min", color=INK_MUTED)

    for name, (color, label) in POLICIES.items():
        policy_rows = rows[rows.policy == name]
        late_pct = 100 * policy_rows.slo_violations.sum() / policy_rows.arrivals.sum()
        # each row is recorded at the end of its interval, so it describes the step before it
        ax_fleet.step(policy_rows.hour, policy_rows.replicas, where="pre", color=color, linewidth=1.4,
                      label=f"{label} ({late_pct:.1f}% late)")
        late = policy_rows.slo_violations.rolling(LATE_WINDOW_INTERVALS, min_periods=1).sum()
        ax_late.plot(policy_rows.hour, late, color=color, linewidth=1.4)
    ax_fleet.set_ylabel("replicas (incl. warming)", color=INK_MUTED)
    ax_late.set_yscale("symlog", linthresh=LATE_AXIS_LINEAR_BELOW)
    ax_late.set_ylabel(f"late requests\nper {LATE_WINDOW_INTERVALS * interval_s / 60:g} min", color=INK_MUTED)
    ax_late.set_xlabel("hour of day", color=INK_MUTED)
    ax_late.set_xticks(range(0, 25, 3))

    for ax in (ax_traffic, ax_fleet, ax_late):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    ax_fleet.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax_traffic.set_title(f"Test day {TIMELINE_DAY} of the code trace, hour by hour (late = first token after "
                         f"{slo_ttft_s:g} s)", loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    cfg = EnvConfig()
    headline = calibration.load().get("headline", {}).get("slo_weights")
    if not headline:
        raise SystemExit("no headline SLO weights; run scripts/choose_headline.py first")
    if not calibration.matches("headline", calibration_stamp(cfg.sim)):
        raise SystemExit("the headline section is out of date; rerun the validation evaluation and choose_headline.py")
    trace = load_trace_compact(trace_path("code"))
    start_s = trace.day_starts()[TIMELINE_DAY]
    rows = run_policies(trace, cfg, start_s, headline)
    rows.to_csv(REPO / "results" / f"timeline_day{TIMELINE_DAY}.csv", index=False)
    out = REPO / "results" / "figures" / f"timeline_day{TIMELINE_DAY}.png"
    plot(rows, start_s, out, cfg.sim.slo_ttft_s)
    print(rows.groupby("policy")[["arrivals", "slo_violations", "replicas"]].agg(
        {"arrivals": "sum", "slo_violations": "sum", "replicas": "mean"}).round(1).to_string())
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
