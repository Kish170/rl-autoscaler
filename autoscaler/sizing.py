"""How many replicas a day's traffic needs

    * Average load from the trace itself: prefill demand and KV-cache demand, in replicas
    * The smallest fixed fleet that meets the SLO, from the fixed-fleet cache
    * The static baselines and the replica budget are sized from these
"""
import numpy as np
from .config import SimConfig
from .trace import DAY_S, Trace


def average_load_replicas(trace: Trace, cfg: SimConfig, days: list[int]) -> tuple[float, float]:
    """Mean prefill demand and mean KV-cache demand over the given days, each in replicas"""
    prefill_seconds, kv_token_seconds = 0.0, 0.0
    for day in days:
        i0, i1 = trace.window(day * DAY_S, (day + 1) * DAY_S)
        prompt = trace.context_tokens[i0:i1].astype(float)
        reply = trace.generated_tokens[i0:i1].astype(float)
        prefill_s = cfg.service.prefill_s(prompt)
        held_s = prefill_s + (reply - 1) * cfg.service.decode_step_s(1, prompt + reply / 2)
        prefill_seconds += prefill_s.sum()
        kv_token_seconds += ((prompt + reply) * held_s).sum()
    elapsed_s = len(days) * DAY_S
    # Little's law: mean tokens held at once = token-seconds held / elapsed seconds
    return prefill_seconds / elapsed_s, kv_token_seconds / elapsed_s / cfg.kv_budget_tokens


def smallest_fleet(meets_slo: np.ndarray, fleet_sizes: np.ndarray) -> int | None:
    """Smallest fleet size that meets the SLO on every day (rows: days, columns: fleet sizes), or None if none does"""
    passing = np.flatnonzero(meets_slo.all(axis=0))
    return int(fleet_sizes[passing[0]]) if len(passing) else None
