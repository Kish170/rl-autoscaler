"""Checks for the baseline scaling policies, on hand-set simulator signals. Run with: python -m pytest -q"""
from types import SimpleNamespace

from autoscaler.policies import HPAPolicy


def signals(total: int, warm: int | None = None, in_flight: float = 0.0, busy: float = 0.0):
    """Stand-in for the simulator: only the signals the policies read"""
    return SimpleNamespace(total_replicas=total, total_warm=total if warm is None else warm, in_flight_per_replica=in_flight,
                           prefill_busy_fraction=busy, cfg=SimpleNamespace(min_replicas=1, max_replicas=100))


def test_hpa_jumps_straight_to_the_desired_count():
    assert HPAPolicy("prefill_busy", target=0.8).act(signals(10, busy=1.0)) == 13 - 10


def test_hpa_holds_inside_the_tolerance_band():
    assert HPAPolicy("prefill_busy", target=0.8).act(signals(10, busy=0.85)) == 0


def test_hpa_scale_up_is_limited_to_doubling_or_four_more_per_15_s():
    # 2 -> max(4, 6) = 6 -> max(12, 10) = 12 within one 30 s decision, though the metric asks for 100
    assert HPAPolicy("in_flight", target=1.0).act(signals(2, in_flight=50.0)) == 12 - 2


def test_hpa_counts_warming_replicas_as_zero_load():
    # 10 warm replicas at 12 requests each need 12 replicas; 5 more are already warming, so no new ones
    assert HPAPolicy("in_flight", target=10.0).act(signals(15, warm=10, in_flight=12.0)) == 0


def test_hpa_scales_past_warming_replicas_when_load_outgrows_them():
    # 10 warm replicas at 20 requests each need 20 replicas, more than the 15 already there or warming
    assert HPAPolicy("in_flight", target=10.0).act(signals(15, warm=10, in_flight=20.0)) == 20 - 15


def test_hpa_scales_down_only_after_the_stabilization_window():
    hpa = HPAPolicy("in_flight", target=10.0, stabilization_s=300, decision_interval_s=30)
    assert hpa.act(signals(10, in_flight=10.0)) == 0
    quiet = [hpa.act(signals(10, in_flight=3.0)) for _ in range(10)]
    assert quiet[:9] == [0] * 9 and quiet[9] == 3 - 10


def test_hpa_holds_its_size_at_an_idle_first_decision():
    assert HPAPolicy("prefill_busy", target=0.8).act(signals(8, busy=0.0)) == 0


def test_hpa_pm1_moves_one_replica_at_a_time():
    hpa = HPAPolicy("in_flight", target=10.0, max_step=1)
    assert hpa.act(signals(10, in_flight=30.0)) == 1
