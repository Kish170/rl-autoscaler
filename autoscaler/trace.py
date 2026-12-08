"""Load the per-request traffic traces produced by scripts/prepare_traces.py

Turns a prepared parquet file into plain NumPy arrays for the simulator, with helpers for working with time:
    * load_trace: reads a parquet file into a Trace (arrival seconds, prompt tokens, reply tokens per request)
    * load_trace_compact: the same trace from a plain .npz copy, much lighter to load than the parquet when many worker processes start at once
    * Trace.day_starts: start time in seconds of each day in the trace
    * Trace.window: index range of the requests arriving in a time window
    * Trace.second_of_day: seconds since midnight, used for the time-of-day features
    * Trace.is_weekend: whether a time falls on Saturday or Sunday (UTC)
    * Trace.scaled: a heavier or lighter version of the traffic with the same daily shape

Notes:
    * All times are seconds since midnight UTC of the trace's first day
    * Only this module deals with parquet files and timestamps; the simulator only sees plain numbers
"""
from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np
import pandas as pd

DAY_S = 24 * 3600
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "cache"


@dataclass
class Trace:
    """One row per request, sorted by arrival time

    arrival_s is seconds since `start` (midnight UTC of the first day), at microsecond precision
    """
    start: pd.Timestamp
    arrival_s: np.ndarray
    context_tokens: np.ndarray
    generated_tokens: np.ndarray

    def __len__(self) -> int:
        return len(self.arrival_s)

    @property
    def duration_s(self) -> float:
        return float(self.arrival_s[-1]) if len(self) else 0.0

    def day_starts(self) -> list[int]:
        """Start time (s) of every day the trace covers"""
        if not len(self):
            return []
        return [d * DAY_S for d in range(int(self.arrival_s[-1] // DAY_S) + 1)]

    def window(self, t0: float, t1: float) -> tuple[int, int]:
        """Index range of requests arriving in [t0, t1)"""
        return int(np.searchsorted(self.arrival_s, t0)), int(np.searchsorted(self.arrival_s, t1))

    @staticmethod
    def second_of_day(t: float) -> float:
        return t % DAY_S

    def is_weekend(self, t: float) -> bool:
        """True if time t (seconds since `start`) falls on a Saturday or Sunday, UTC"""
        weekday = (self.start.day_of_week + int(t // DAY_S)) % 7
        return weekday >= 5

    def scaled(self, factor: float, seed: int = 0) -> "Trace":
        """Change traffic volume by `factor` while keeping its daily shape.

        factor < 1 keeps a random subset of requests. factor > 1 adds copies of
        requests shifted by up to 1 s. Use when the trace is too light (or heavy)
        for the replica budget.
        """
        if not len(self):
            return self
        rng = np.random.default_rng(seed)
        whole, frac = int(factor), factor - int(factor)
        parts = [np.arange(len(self))] * whole
        if frac > 0:
            parts.append(np.flatnonzero(rng.random(len(self)) < frac))
        idx = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
        jitter = np.zeros(len(idx))
        if whole >= 1:
            jitter[len(self):] = rng.random(len(idx) - len(self))
        t = self.arrival_s[idx] + jitter
        inside = t <= self.arrival_s[-1]
        t, idx = t[inside], idx[inside]
        order = np.argsort(t, kind="stable")
        return Trace(self.start, t[order], self.context_tokens[idx][order], self.generated_tokens[idx][order])


def load_trace_compact(path: str, cache_dir: Path = CACHE_DIR) -> Trace:
    """Load a trace from its .npz copy in cache_dir, writing the copy from the parquet file first if it is missing or older"""
    compact = cache_dir / (Path(path).stem + ".npz")
    if not compact.exists() or compact.stat().st_mtime < Path(path).stat().st_mtime:
        trace = load_trace(path)
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = compact.with_name(compact.name + f".partial-{os.getpid()}")
        with open(partial, "wb") as f:
            np.savez(f, start=np.array(str(trace.start)), arrival_s=trace.arrival_s,
                     context_tokens=trace.context_tokens.astype(np.int32), generated_tokens=trace.generated_tokens.astype(np.int32))
        os.replace(partial, compact)
    with np.load(compact) as data:
        return Trace(pd.Timestamp(str(data["start"])), data["arrival_s"], data["context_tokens"], data["generated_tokens"])


def load_trace(path: str) -> Trace:
    df = pd.read_parquet(path)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    start = ts.iloc[0].normalize()
    arrival = (ts - start).dt.total_seconds().to_numpy(dtype=np.float64)
    order = np.argsort(arrival, kind="stable")
    return Trace(
        start=start,
        arrival_s=arrival[order],
        context_tokens=df["context_tokens"].to_numpy()[order],
        generated_tokens=df["generated_tokens"].to_numpy()[order],
    )
