"""Agent figure checks. Run with:  python -m pytest -q"""
import importlib.util
from pathlib import Path
import numpy as np
from agents.qlearning import QLearningAgent
from autoscaler.config import SimConfig

spec = importlib.util.spec_from_file_location("plot_agents", Path(__file__).parents[1] / "scripts" / "plot_agents.py")
plot_agents = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot_agents)


def test_state_grids_place_each_state_in_its_cell():
    agent = QLearningAgent(SimConfig())
    # backlog bin 4, 7 warm replicas, time bucket 3, nothing warming, weekday
    s = int(np.ravel_multi_index((4, 7, 3, 0, 0), agent.state_shape))
    agent.visits[s] = [1, 2, 3]
    agent.q[s] = [-3.0, -2.0, -1.0]
    actions, visits = plot_agents.state_grids(agent, warming=0)
    assert actions[3, 7, 4] == 2 and visits[3, 7, 4] == 6
    assert (actions >= 0).sum() == 1 and visits.sum() == 6
    # the same state with a replica warming is a different row of the figure
    assert (plot_agents.state_grids(agent, warming=1)[0] < 0).all()


def test_figures_are_written(tmp_path):
    agent = QLearningAgent(SimConfig())
    agent.update(0, 1, -1.0, 0)
    plot_agents.plot_action_map(agent, "map", tmp_path / "map.png")
    plot_agents.plot_visits(agent, "visits", tmp_path / "visits.png")
    assert (tmp_path / "map.png").stat().st_size > 0 and (tmp_path / "visits.png").stat().st_size > 0
