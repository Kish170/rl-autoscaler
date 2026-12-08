"""Checks for choosing the tuned HPA's settings. Run with: python -m pytest -q"""
import pandas as pd
from autoscaler.tuning import pick_hpa_settings


def runs(rows, metric: str = "in_flight") -> pd.DataFrame:
    grid = pd.DataFrame(rows, columns=["target", "stabilization_s", "day", "slo_violation_rate", "replica_minutes"])
    return grid.assign(metric=metric)


def test_validation_day_picks_the_cheapest_settings_that_met_the_slo_in_training_and_on_validation():
    # (1, 300) misses on training day 0 though its mean passes; (3, 300) is cheapest on day 4 but misses there;
    # of the rest, (2, 300) is cheaper than (2, 600)
    grid = runs([(1, 300, 0, 0.09, 900), (1, 300, 1, 0.00, 900), (1, 300, 4, 0.01, 500),
                 (3, 300, 0, 0.01, 900), (3, 300, 1, 0.01, 900), (3, 300, 4, 0.07, 600),
                 (2, 300, 0, 0.02, 950), (2, 300, 1, 0.02, 950), (2, 300, 4, 0.03, 700),
                 (2, 600, 0, 0.01, 990), (2, 600, 1, 0.01, 990), (2, 600, 4, 0.00, 800)])
    assert pick_hpa_settings(grid, train_days=[0, 1], validation_day=4, max_violation_rate=0.05) == (("in_flight", 2, 300), True)


def test_fewest_validation_violations_win_when_no_shortlisted_settings_meet_the_slo_there():
    grid = runs([(2, 300, 0, 0.02, 950), (2, 300, 4, 0.20, 700),
                 (2, 600, 0, 0.01, 990), (2, 600, 4, 0.08, 800)])
    assert pick_hpa_settings(grid, train_days=[0], validation_day=4, max_violation_rate=0.05) == (("in_flight", 2, 600), False)


def test_no_settings_are_chosen_when_none_meet_the_slo_in_training():
    grid = runs([(2, 300, 0, 0.30, 950), (2, 300, 4, 0.01, 700)])
    assert pick_hpa_settings(grid, train_days=[0], validation_day=4, max_violation_rate=0.05) == (None, False)


def test_settings_with_the_same_target_and_window_but_different_metrics_are_judged_separately():
    grid = pd.concat([runs([(0.8, 300, 0, 0.01, 900), (0.8, 300, 4, 0.01, 800)], metric="in_flight"),
                      runs([(0.8, 300, 0, 0.01, 900), (0.8, 300, 4, 0.01, 700)], metric="prefill_busy")])
    assert pick_hpa_settings(grid, train_days=[0], validation_day=4, max_violation_rate=0.05) == (("prefill_busy", 0.8, 300), True)
