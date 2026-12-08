"""Choosing the tuned HPA's settings from grid-search results

    * Settings must meet the SLO on every training day to be considered
    * The validation day then chooses among them, as it does for the RL agents' settings
"""
from collections.abc import Sequence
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
