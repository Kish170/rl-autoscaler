"""Choosing settings from grid-search results

    * Tuned HPA: settings must meet the SLO on every training day. The validation day then chooses among them,
      as it does for the RL agents' settings
    * SLO weights (lambda) for the RL agents and trade-off curves: the range over which the oracle goes from
      mostly late to almost never late
    * RL agents' training settings: the best mean return over seeds on the validation day
    * Headline SLO weight of each RL agent and oracle: the cheapest weight meeting the SLO on the validation day
"""
from collections.abc import Sequence
import numpy as np
import pandas as pd

SETTING_COLUMNS = ["metric", "target", "stabilization_s"]


def pick_hpa_settings(runs: pd.DataFrame, train_days: Sequence[int], validation_day: int,
                      max_violation_rate: float) -> tuple[tuple | None, bool]:
    """Cheapest settings on the validation day among those meeting the SLO on every training day

    runs has one row per (metric, target, stabilization_s, day) with slo_violation_rate and replica_minutes.
    Returns the chosen (metric, target, stabilization_s), or None if no settings meet the SLO on every training day,
    and whether the choice also meets the SLO on the validation day (if none does, the fewest violations win).
    """
    worst_train = runs[runs.day.isin(train_days)].groupby(SETTING_COLUMNS).slo_violation_rate.max()
    shortlist = worst_train[worst_train <= max_violation_rate].index
    if shortlist.empty:
        return None, False
    validation = runs[runs.day == validation_day].set_index(SETTING_COLUMNS).loc[shortlist]
    within_slo = validation[validation.slo_violation_rate <= max_violation_rate]
    if not within_slo.empty:
        return within_slo.replica_minutes.idxmin(), True
    return validation.sort_values(["slo_violation_rate", "replica_minutes"]).index[0], False


def pick_slo_weights(mean_rate: pd.Series, worst_rate: pd.Series, most_late: float, fewest_late: float,
                     count: int) -> list[float]:
    """count log-spaced SLO weights from where the oracle's mean violation rate first drops to most_late to where its
    worst-day rate first drops to fewest_late (or the largest weight searched, if it never does)

    Both series are indexed by SLO weight. Raises ValueError if no weight brings the mean down to most_late, or if
    both ends fall on the same weight (the grid is too coarse to span the range).
    """
    mean_rate, worst_rate = mean_rate.sort_index(), worst_rate.sort_index()
    cheap = mean_rate[mean_rate <= most_late]
    if cheap.empty:
        raise ValueError(f"no SLO weight brings the violation rate down to {most_late:.0%}; extend the grid upwards")
    safe = worst_rate[worst_rate <= fewest_late]
    low, high = cheap.index[0], (safe.index[0] if not safe.empty else worst_rate.index[-1])
    if low >= high:
        raise ValueError("the violation rate falls from most_late to fewest_late within one grid step; refine the grid")
    return [float(f"{weight:.2g}") for weight in np.geomspace(low, high, count)]


def pick_best_validation_return(runs: pd.DataFrame, setting_columns: list[str]):
    """Settings with the highest validation-day return, averaged over training seeds

    runs has one row per (settings, seed) with the validation-day "return"
    """
    return runs.groupby(setting_columns)["return"].mean().idxmax()


def pick_headline_weights(runs: pd.DataFrame, max_violation_rate: float) -> dict[str, tuple[float, bool]]:
    """Per policy family, the SLO weight that is cheapest on the validation day among those meeting the SLO there

    runs has one row per (family, slo_weight, seed) with slo_violation_rate and replica_minutes; seeds are averaged
    first. Returns family -> (weight, whether it meets the SLO); if no weight does, the fewest violations win.
    """
    picks = {}
    for family, rows in runs.groupby("family"):
        by_weight = rows.groupby("slo_weight")[["slo_violation_rate", "replica_minutes"]].mean()
        within_slo = by_weight[by_weight.slo_violation_rate <= max_violation_rate]
        if within_slo.empty:
            picks[family] = (float(by_weight.slo_violation_rate.idxmin()), False)
        else:
            picks[family] = (float(within_slo.replica_minutes.idxmin()), True)
    return picks
