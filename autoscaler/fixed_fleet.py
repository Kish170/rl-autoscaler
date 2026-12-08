"""Runs of the simulator with a fleet that never scales

    * The fixed-fleet cache, static sizing, the oracle and the static baselines all build on these runs
    * Many runs are independent of each other, so they can be spread over several CPU cores
    * Each cache file is stamped with the code, SLO threshold and trace it came from, and read only if they still match

Notes:
    * A fixed fleet never scales, so its results do not depend on the cold-start delay
"""
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import os
from pathlib import Path
import subprocess
import numpy as np
from .config import SimConfig
from .metrics import EpisodeRecorder
from .simulator import EndpointSimulator
from .trace import CACHE_DIR, DAY_S, Trace, load_trace_compact

REPO = Path(__file__).resolve().parents[1]
SIMULATOR_PATHS = ("autoscaler", ":(exclude)autoscaler/calibration.json", ":(exclude)autoscaler/sizing.py",
                   "scripts/build_fixed_fleet_cache.py")
MAX_WORKERS = 6 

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


def trace_path(trace_name: str) -> str:
    """Processed parquet file for one trace"""
    return str(REPO / "data" / "processed" / f"{trace_name}.parquet")


def simulator_version() -> str:
    """The last commit that changed the simulator code, with -dirty if it has uncommitted changes"""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", *SIMULATOR_PATHS)
    return git("log", "-1", "--format=%h", "--", *SIMULATOR_PATHS) + ("-dirty" if dirty else "")


def cache_stamp(trace_name: str) -> dict:
    """What a fixed-fleet cache for this trace must be built from: simulator commit, SLO threshold and trace file"""
    return {"simulator_version": simulator_version(), "slo_ttft_s": SimConfig().slo_ttft_s,
            "trace_mtime_s": os.path.getmtime(trace_path(trace_name))}


def is_current(cache_file: Path, stamp: dict) -> bool:
    """Whether a cache file exists and was built with exactly this stamp from committed simulator code"""
    if not cache_file.exists() or stamp["simulator_version"].endswith("-dirty"):
        return False
    with np.load(cache_file) as cache:
        return all(cache[key].item() == value for key, value in stamp.items())


def load_cache(trace_name: str, time_scale: float) -> dict[str, np.ndarray]:
    """The fixed-fleet cache for one trace and time scale; refuses a file built from other code, SLO or trace"""
    path = cache_path(trace_name, time_scale)
    if not is_current(path, cache_stamp(trace_name)):
        raise RuntimeError(f"{path.name} is missing or stale (or the simulator code is uncommitted); "
                           "commit, then rerun scripts/build_fixed_fleet_cache.py")
    with np.load(path) as cache:
        return {key: cache[key] for key in cache.files}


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
