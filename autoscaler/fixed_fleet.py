"""Runs of the simulator with a fleet that never scales

    * The fixed-fleet cache, static sizing, the oracle and the static baselines all build on these runs
    * Many runs are independent of each other, so they can be spread over several CPU cores
    * Each cache file is stamped with the code, SLO threshold and trace it came from, and read only if they still match

Notes:
    * A fixed fleet never scales, so its results do not depend on the cold-start delay
"""
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import hashlib
import os
from pathlib import Path
import numpy as np
from .config import SimConfig
from .metrics import EpisodeRecorder
from .simulator import EndpointSimulator
from .trace import CACHE_DIR, DAY_S, Trace, load_trace_compact

REPO = Path(__file__).resolve().parents[1]
SIMULATOR_FILES = tuple(REPO / name for name in (
    "autoscaler/simulator.py", "autoscaler/config.py", "autoscaler/service_model.json", "autoscaler/metrics.py",
    "autoscaler/trace.py", "autoscaler/fixed_fleet.py", "scripts/build_fixed_fleet_cache.py"))
CALIBRATION_FILES = SIMULATOR_FILES + tuple(REPO / "autoscaler" / name for name in ("env.py", "policies.py", "oracle.py"))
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


def code_hash(files: tuple[Path, ...] = SIMULATOR_FILES) -> str:
    """Short fingerprint of the files' contents; it changes whenever any of them is edited"""
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def cache_stamp(trace_name: str) -> dict:
    """What a fixed-fleet cache for this trace must be built from: simulator code, SLO threshold and trace file"""
    return {"code_hash": code_hash(), "slo_ttft_s": SimConfig().slo_ttft_s,
            "trace_mtime_s": os.path.getmtime(trace_path(trace_name))}


def calibration_stamp(cfg: SimConfig, with_fleet_limits: bool = True) -> dict:
    """What a calibration result is measured with: the code that runs, the SLO threshold and (optionally) the fleet limits"""
    stamp = {"code_hash": code_hash(CALIBRATION_FILES), "slo_ttft_s": cfg.slo_ttft_s}
    if with_fleet_limits:
        stamp.update(max_replicas=cfg.max_replicas, initial_replicas=cfg.initial_replicas)
    return stamp


def is_current(cache_file: Path, stamp: dict) -> bool:
    """Whether a cache file exists and was built with exactly this stamp"""
    if not cache_file.exists():
        return False
    with np.load(cache_file) as cache:
        return all(key in cache.files and cache[key].item() == value for key, value in stamp.items())


def load_cache(trace_name: str, time_scale: float) -> dict[str, np.ndarray]:
    """The fixed-fleet cache for one trace and time scale; refuses a file built from other code, SLO or trace"""
    path = cache_path(trace_name, time_scale)
    if not is_current(path, cache_stamp(trace_name)):
        raise RuntimeError(f"{path.name} is missing or stale; rerun scripts/build_fixed_fleet_cache.py")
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
