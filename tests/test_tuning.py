"""Checks for choosing the tuned HPA's settings. Run with: python -m pytest -q"""
import pandas as pd
import pytest

from autoscaler.tuning import pick_best_validation_return, pick_headline_weights, pick_hpa_settings, pick_slo_weights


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


def test_slo_weights_span_from_mostly_late_on_average_to_almost_never_late_on_the_worst_day():
    # the mean first drops to 50% at weight 0.01; the worst day first drops to 0.01% at weight 1 (the mean already at 0.1)
    weights = [0.001, 0.01, 0.03, 0.1, 1.0, 10.0]
    mean = pd.Series([0.9, 0.5, 0.2, 0.0001, 0.00005, 0.0], index=weights)
    worst = pd.Series([1.0, 0.8, 0.4, 0.002, 0.0001, 0.0], index=weights)
    assert pick_slo_weights(mean, worst, most_late=0.5, fewest_late=0.0001, count=3) == [0.01, 0.1, 1.0]


def test_slo_weights_end_at_the_largest_weight_when_the_oracle_never_gets_almost_never_late():
    rates = pd.Series([0.9, 0.4, 0.05], index=[0.01, 0.1, 1.0])
    assert pick_slo_weights(rates, rates, most_late=0.5, fewest_late=0.0001, count=2) == [0.1, 1.0]


def test_slo_weights_fail_when_the_oracle_is_always_mostly_late():
    rates = pd.Series([0.9, 0.8], index=[0.01, 0.1])
    with pytest.raises(ValueError):
        pick_slo_weights(rates, rates, most_late=0.5, fewest_late=0.0001, count=2)


def test_slo_weights_fail_when_one_grid_step_spans_the_whole_range():
    rates = pd.Series([0.9, 0.0], index=[0.01, 0.1])
    with pytest.raises(ValueError):
        pick_slo_weights(rates, rates, most_late=0.5, fewest_late=0.0001, count=2)


def test_agent_settings_are_chosen_by_mean_validation_return_over_seeds():
    # (0.99, 0.1) has the single best seed but a bad second one; (0.97, 0.2) is better on average
    grid = pd.DataFrame([(0.99, 0.1, 0, -40.0), (0.99, 0.1, 1, -100.0), (0.97, 0.2, 0, -50.0), (0.97, 0.2, 1, -60.0)],
                        columns=["gamma", "alpha", "seed", "return"])
    assert pick_best_validation_return(grid, ["gamma", "alpha"]) == (0.97, 0.2)


def test_headline_weight_is_the_cheapest_meeting_the_slo_on_average_over_seeds():
    # ppo: 0.01 misses on average; 0.1 meets it on average (one seed over 5%) but costs more than 1.0, which wins.
    # qlearning: nothing meets the SLO, so the fewest violations win, at a middle weight
    grid = pd.DataFrame([("ppo", 0.01, 0, 0.20, 100), ("ppo", 0.01, 1, 0.10, 100),
                         ("ppo", 0.1, 0, 0.06, 320), ("ppo", 0.1, 1, 0.02, 320),
                         ("ppo", 1.0, 0, 0.01, 300), ("ppo", 1.0, 1, 0.01, 300),
                         ("qlearning", 0.1, 0, 0.30, 200), ("qlearning", 1.0, 0, 0.08, 300),
                         ("qlearning", 3.2, 0, 0.12, 400)],
                        columns=["family", "slo_weight", "seed", "slo_violation_rate", "replica_minutes"])
    assert pick_headline_weights(grid, max_violation_rate=0.05) == {"ppo": (1.0, True), "qlearning": (1.0, False)}
