"""Runs of the simulator with a fleet that never scales

    * The fixed-fleet cache, static sizing, the oracle and the static baselines all build on these runs
    * Many runs are independent of each other, so they can be spread over several CPU cores

Notes:
    * A fixed fleet never scales, so its results do not depend on the cold-start delay
"""
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import os
from pathlib import Path
import numpy as np
from .config import SimConfig
from .metrics import EpisodeRecorder
from .simulator import EndpointSimulator
from .trace import CACHE_DIR, DAY_S, Trace, load_trace_compact

MAX_WORKERS = 6  # each worker holds its own copy of the trace; more than 6 ran out of memory

_worker_trace: Trace | None = None


def simulate_fixed_fleet(trace: Trace, cfg: SimConfig, day: int, replicas: int) -> tuple[np.ndarray, dict]:
    """Simulate one day with a fleet that never scales. Return per-interval SLO violations and the episode metrics"""
    cfg = dataclasses.replace(cfg, initial_replicas=replicas, min_replicas=min(cfg.min_replicas, replicas),
                              max_replicas=max(cfg.max_replicas, replicas))
    sim = EndpointSimulator(cfg, trace, day * DAY_S, DAY_S)
    recorder = EpisodeRecorder()
    violations = []
    while not sim.done:
        stats = sim.run_interval()
        recorder.record(stats, 0, sim.total_replicas)
        violations.append(stats.slo_violations)
    return np.array(violations), recorder.summary(sim)


def cache_path(trace_name: str, time_scale: float) -> Path:
    """File holding the fixed-fleet cache for one trace and service time scale"""
    return CACHE_DIR / f"fixed_fleet_{trace_name}_ts{time_scale:g}.npz"


def is_current(cache_file: Path, stamp: dict) -> bool:
    """Whether a cache file exists and was built with exactly this stamp from committed simulator code"""
    if not cache_file.exists() or stamp["simulator_version"].endswith("-dirty"):
        return False
    with np.load(cache_file) as cache:
        return all(cache[key].item() == value for key, value in stamp.items())


def _load_worker_trace(path: str) -> None:
    global _worker_trace
    _worker_trace = load_trace_compact(path)


def _run_job(job):
    fn, args = job
    return fn(_worker_trace, *args)


def run_in_parallel(fn, jobs: list[tuple], trace_path: str) -> list:
    """Run fn(trace, *job) for every job, spread over worker processes, and return the results in job order

    Each job is an independent simulation; fn must be a module-level function so workers can import it.
    """
    load_trace_compact(trace_path)  # writes the compact copy once, before workers start reading it
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 2, MAX_WORKERS))
    with ProcessPoolExecutor(workers, initializer=_load_worker_trace, initargs=(trace_path,)) as pool:
        return list(pool.map(_run_job, [(fn, job) for job in jobs]))
