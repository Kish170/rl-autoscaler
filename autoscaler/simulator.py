"""Event-driven, trace-driven simulator of an LLM inference endpoint

Model:
    * Every request keeps its own arrival time and token counts from the trace
    * Each warm replica runs up to `max_running_requests` requests at once (continuous batching)
    * A router sends a new request to the warm replica with the fewest running requests
    * If every slot is busy, the request waits in one FIFO queue
    * When a request starts on a replica, its service time is fixed: prefill(own prompt) + (generated - 1) * decode_step(batch, context) using the replica's batch size and total context at that moment.
    * TTFT = queue wait + prefill.  End-to-end latency = finish - arrival
    * A replica added by the autoscaler serves only after `cold_start_s`; it costs money while warming
    * A removed replica stops taking requests and lets its running ones finish (it is no longer charged)

Notes:
    * Time jumps from one event to the next (arrival, finish, replica ready, or the end of the decision interval), so all times are exact; nothing is rounded
"""
from collections import deque
from dataclasses import dataclass
import heapq
import math
import numpy as np
from .config import SimConfig
from .trace import Trace


@dataclass
class IntervalStats:
    """What happened during one decision interval"""
    arrivals: int = 0
    arrival_tokens: float = 0.0
    started: int = 0
    slo_violations: int = 0
    replica_seconds: float = 0.0


class EndpointSimulator:
    def __init__(self, cfg: SimConfig, trace: Trace, start_s: float, length_s: float):
        self.cfg = cfg
        self.t = float(start_s)
        self.end_t = float(start_s + length_s)
        self._load_requests(trace, start_s, self.end_t)

        # replica state
        self.replicas_to_requests: dict[int, int] = {}
        self.replicas_to_kv_sum: dict[int, float] = {}
        self.warm_replicas: list[int] = []
        self.warming_replicas: deque[tuple[float, int]] = deque()  # (ready time, replica id)
        self._next_id = 0

        # requests in flight
        self.request_completions: list[tuple[float, int, float]] = []  # heap of (finish time, replica id, kv)
        self.request_queue: deque[int] = deque()

        if not cfg.min_replicas <= cfg.initial_replicas <= cfg.max_replicas:
            raise ValueError(f"initial_replicas={cfg.initial_replicas} must lie in "
                             f"[min_replicas={cfg.min_replicas}, max_replicas={cfg.max_replicas}]")
        for _ in range(cfg.initial_replicas):
            self._new_replica(warm=True)

    def _load_requests(self, trace: Trace, t0: float, t1: float) -> None:
        """Slice the requests arriving in [t0, t1) from the trace and precompute what the event loop needs"""
        i0, i1 = trace.window(t0, t1)
        self.n = i1 - i0
        self.arrival = trace.arrival_s[i0:i1]
        self.ctx = trace.context_tokens[i0:i1].astype(np.float64)
        self.gen = trace.generated_tokens[i0:i1].astype(np.int64)
        self.prefill = self.cfg.service.prefill_s(self.ctx)
        self.kv = self.ctx + self.gen / 2.0  # average context a request holds while decoding

        # Python lists for the per-request event loop (much faster than indexing NumPy arrays one item at a time)
        self._arr_l = self.arrival.tolist()
        self._pre_l = self.prefill.tolist()
        self._kv_l = self.kv.tolist()
        self._steps_l = np.maximum(self.gen - 1, 0).tolist()
        self._tok_l = (self.ctx + self.gen).tolist()
        self._ttft_l = [math.nan] * self.n
        self._e2e_l = [math.nan] * self.n
        self.next_i = 0

    @property
    def ttft(self) -> np.ndarray:
        return np.asarray(self._ttft_l)

    @property
    def e2e(self) -> np.ndarray:
        return np.asarray(self._e2e_l)

    @property
    def done(self) -> bool:
        return self.t >= self.end_t

    @property
    def warm(self) -> int:
        return len(self.warm_replicas)

    @property
    def total_replicas(self) -> int:
        return len(self.warm_replicas) + len(self.warming_replicas)

    @property
    def waiting(self) -> int:
        """Requests that have not started prefill (the global queue)"""
        return len(self.request_queue)

    @property
    def prefill_backlog_s(self) -> float:
        """Mean seconds until each warm replica can start a new prefill (0 while prefills are not queued per replica)"""
        return 0.0

    @property
    def kv_occupancy(self) -> float:
        """Share of warm replicas' capacity in use (batch slots for now); 1.0 when nothing is warm"""
        if not self.warm_replicas:
            return 1.0
        running = sum(self.replicas_to_requests[r] for r in self.warm_replicas)
        return running / (len(self.warm_replicas) * self.cfg.max_running_requests)

    @property
    def in_flight_per_replica(self) -> float:
        """Running plus waiting requests per warm replica"""
        running = sum(self.replicas_to_requests[r] for r in self.warm_replicas)
        return (running + self.waiting) / max(self.warm, 1)

    # replica helpers

    def _new_replica(self, warm: bool) -> None:
        """Create a replica that is either warm now or ready after the cold start"""
        rid = self._next_id
        self._next_id += 1
        self.replicas_to_requests[rid] = 0
        self.replicas_to_kv_sum[rid] = 0.0
        if warm:
            self.warm_replicas.append(rid)
        else:
            self.warming_replicas.append((self.t + self.cfg.cold_start_s, rid))

    def _delete_replica(self, rid: int) -> None:
        del self.replicas_to_requests[rid], self.replicas_to_kv_sum[rid]

    def _least_busy_warm_replica(self) -> int:
        return min(self.warm_replicas, key=self.replicas_to_requests.__getitem__)

    def _has_free_slot(self, rid: int) -> bool:
        return self.replicas_to_requests[rid] < self.cfg.max_running_requests

    # scaling

    def scale(self, delta: int) -> int:
        """Add or remove replicas within the budget. Returns the change actually applied"""
        target = int(np.clip(self.total_replicas + delta, self.cfg.min_replicas, self.cfg.max_replicas))
        applied = target - self.total_replicas
        for _ in range(max(applied, 0)):
            self._new_replica(warm=False)
        for _ in range(max(-applied, 0)):
            self._remove_replica()
        return applied

    def _remove_replica(self) -> None:
        """Cancel a replica that is still starting if there is one, otherwise drain the least-busy warm replica"""
        if self.warming_replicas:
            _, rid = self.warming_replicas.pop()
            self._delete_replica(rid)
        else:
            rid = self._least_busy_warm_replica()
            self.warm_replicas.remove(rid)
            if self.replicas_to_requests[rid] == 0:
                self._delete_replica(rid)  # otherwise it is deleted when its last request finishes

    # starting requests

    def _route(self, i: int, t: float, stats: IntervalStats) -> None:
        """Send request i to the least-busy warm replica if it has a free slot, otherwise queue it"""
        if self.warm_replicas:
            rid = self._least_busy_warm_replica()
            if self._has_free_slot(rid):
                self._start(i, rid, t, stats)
                return
        self.request_queue.append(i)

    def _fill_from_queue(self, rid: int, t: float, stats: IntervalStats) -> None:
        """Start waiting requests on replica rid until it has no free slot or the queue is empty"""
        while self.request_queue and self._has_free_slot(rid):
            self._start(self.request_queue.popleft(), rid, t, stats)

    def _start(self, i: int, rid: int, t: float, stats: IntervalStats) -> None:
        """Start request i on replica rid at time t"""
        finish = self._occupy_replica(i, rid, t)
        self._record_latencies(i, t, finish, stats)

    def _occupy_replica(self, i: int, rid: int, t: float) -> float:
        """Add request i to replica rid's batch, schedule when it finishes, and return that finish time"""
        kv = self._kv_l[i]
        batch = self.replicas_to_requests[rid] + 1
        replica_kv = self.replicas_to_kv_sum[rid] + kv
        finish = t + self._pre_l[i] + self._steps_l[i] * self.cfg.service.decode_step_s(batch, replica_kv)
        self.replicas_to_requests[rid] = batch
        self.replicas_to_kv_sum[rid] = replica_kv
        heapq.heappush(self.request_completions, (finish, rid, kv))
        return finish

    def _record_latencies(self, i: int, t: float, finish: float, stats: IntervalStats) -> None:
        """Store request i's TTFT and end-to-end latency, and count it as started (and as a violation if TTFT > SLO)"""
        arrival = self._arr_l[i]
        ttft = (t - arrival) + self._pre_l[i]
        self._ttft_l[i] = ttft
        self._e2e_l[i] = finish - arrival
        stats.started += 1
        if ttft > self.cfg.slo_ttft_s:
            stats.slo_violations += 1

    # event loop

    def run_interval(self) -> IntervalStats:
        """Process every event up to the end of this decision interval, in time order"""
        stats = IntervalStats()
        t_end = min(self.t + self.cfg.decision_interval_s, self.end_t)
        stats.replica_seconds = self.total_replicas * (t_end - self.t)
        inf = math.inf

        while True:
            t_arrival = self._arr_l[self.next_i] if self.next_i < self.n else inf
            t_finish = self.request_completions[0][0] if self.request_completions else inf
            t_ready = self.warming_replicas[0][0] if self.warming_replicas else inf

            if t_finish <= t_arrival and t_finish <= t_ready:  # on ties, finishes go first so freed slots can be reused
                if t_finish > t_end:
                    break
                self._handle_finish(t_finish, stats)
            elif t_ready <= t_arrival:
                if t_ready > t_end:
                    break
                self._handle_replica_ready(t_ready, stats)
            else:
                if t_arrival >= t_end:
                    break
                self._handle_arrival(t_arrival, stats)

        self.t = t_end
        return stats

    def _handle_finish(self, t: float, stats: IntervalStats) -> None:
        """A running request finishes: free its slot and KV memory, then refill or retire its replica"""
        _, rid, kv = heapq.heappop(self.request_completions)
        self.replicas_to_requests[rid] -= 1
        self.replicas_to_kv_sum[rid] -= kv
        if self.replicas_to_requests[rid] == 0 and rid not in self.warm_replicas:
            self._delete_replica(rid)  # a drained replica is gone
        elif self.request_queue and rid in self.warm_replicas:
            self._fill_from_queue(rid, t, stats)

    def _handle_replica_ready(self, t: float, stats: IntervalStats) -> None:
        """A replica finishes its cold start: it becomes warm and takes waiting requests"""
        _, rid = self.warming_replicas.popleft()
        self.warm_replicas.append(rid)
        self._fill_from_queue(rid, t, stats)

    def _handle_arrival(self, t: float, stats: IntervalStats) -> None:
        """A request arrives: count it, then route it, or queue it behind earlier arrivals (FIFO)"""
        i = self.next_i
        self.next_i += 1
        stats.arrivals += 1
        stats.arrival_tokens += self._tok_l[i]
        if self.request_queue:
            self.request_queue.append(i)
        else:
            self._route(i, t, stats)

    # end of episode

    def overdue_waiting(self) -> int:
        """Requests still queued that have already waited longer than the SLO"""
        q = np.fromiter(self.request_queue, dtype=np.int64, count=len(self.request_queue))
        if len(q) == 0:
            return 0
        return int(np.sum((self.t - self.arrival[q]) + self.prefill[q] > self.cfg.slo_ttft_s))
