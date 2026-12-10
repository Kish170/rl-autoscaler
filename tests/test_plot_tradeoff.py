"""Trade-off figure checks. Run with:  python -m pytest -q"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("plot_tradeoff", Path(__file__).parents[1] / "scripts" / "plot_tradeoff.py")
plot_tradeoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot_tradeoff)


def test_points_average_raw_rates_and_floor_only_when_drawn():
    rows = pd.DataFrame([(0.1, 0, 5, 0.02, 100.0), (0.1, 0, 6, 0.04, 300.0), (0.1, 1, 5, 0.0, 200.0),
                         (0.1, 1, 6, 0.0, 200.0)], columns=["slo_weight", "seed", "day", "slo_violation_rate",
                                                            "replica_minutes"])
    points = plot_tradeoff.per_seed_points(rows, "slo_weight").set_index("seed")
    # seed 0: 3% late at 200 replica-minutes; seed 1 had no late requests, kept at 0 so means match the main table
    assert np.isclose(points.loc[0, "viol_pct"], 3.0) and np.isclose(points.loc[0, "replica_minutes"], 200.0)
    assert points.loc[1, "viol_pct"] == 0.0
    assert plot_tradeoff.floored(points.viol_pct).loc[1] == plot_tradeoff.VIOLATION_FLOOR_PCT
