"""Event-driven, trace-driven simulator of an LLM inference endpoint

Model:
    * Every request keeps its own arrival time and token counts from the trace
    * A replica admits a request only if it holds fewer than `max_running_requests` admitted requests and the request's prompt + reply fits in its KV token budget
    * A router sends a new request to the warm replica with room whose prefill line clears soonest. If no replica has room, the request waits in one central FIFO queue
    * Whenever capacity frees up, the queue head is sent to the best replica with room until the head fits nowhere
    * Each replica runs prefills one at a time
    * Decode starts at prefill end and its length is fixed
    * TTFT = queue wait + prefill-line wait + prefill
    * End-to-end latency = finish - arrival
    * A replica added by the autoscaler serves only after `cold_start_s`; it costs money while warming
    * A removed replica stops taking requests and lets its running ones finish (it is no longer charged)
    * A request violates the SLO if its TTFT exceeds `slo_ttft_s`; each violation is charged once, in the decision interval where it becomes known
    * Uses of the timing formulas outside the range they were fitted on are counted in `out_of_fit_range`

Notes:
    * Time jumps from one event to the next (arrival, finish, replica ready, or the end of the decision interval), so all times are exact; nothing is rounded
"""
from collections import deque
from dataclasses import dataclass
import heapq
import math
import warnings
import numpy as np
from .config import SimConfig
from .trace import Trace


@dataclass
class IntervalStats:
    """What happened during one decision interval

    slo_violations counts each late request once, in the interval its lateness became known: when it was admitted,
    or, if it is still in the global queue, when it has waited too long to meet the SLO
    """
    arrivals: int = 0
    arrival_tokens: float = 0.0
    started: int = 0
    slo_violations: int = 0
    replica_seconds: float = 0.0


class EndpointSimulator:
    """One episode of the endpoint: replays the trace's requests against a fleet that the policy scales"""

    def __init__(self, cfg: SimConfig, trace: Trace, start_s: float, length_s: float):
        self.cfg = cfg
        self.start_s = float(start_s)
        self.now_s = float(start_s)
        self.episode_end_s = float(start_s + length_s)
        self._load_requests(trace, start_s, self.episode_end_s)

        # replica state
        self.replicas_to_requests: dict[int, int] = {}
        self.replicas_to_kv_sum: dict[int, float] = {}
        self.replicas_to_reserved_tokens: dict[int, float] = {}
        self.replicas_to_prefill_free_at: dict[int, float] = {}
        self.replicas_to_prefill_starts: dict[int, deque[float]] = {}
        self._kv_budget = cfg.kv_budget_tokens
        self.out_of_fit_range = 0
        self._count_out_of_fit_range(int(np.sum(self.ctx + self.gen > cfg.service.fit_max_context)))
        if self.n and max(self._tokens_list) > self._kv_budget:
            raise ValueError(f"a request needs {max(self._tokens_list):.0f} tokens but a replica's KV budget is {self._kv_budget}; "
                             "it could never be admitted and would block the queue")
        self.warm_replicas: list[int] = []
        self.warming_replicas: deque[tuple[float, int]] = deque()  # (ready time, replica id)
        self._next_id = 0

        # requests in flight
        self.request_completions: list[tuple[float, int, int]] = []  # heap of (finish time, replica id, request index)
        self.request_queue: deque[int] = deque()
        self._prefill_spans: list[tuple[int, float, float]] = []  # (replica id, prefill start, first token time)
        self._last_prefill_busy_s = 0.0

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
        self._arrival_list = self.arrival.tolist()
        self._prefill_list = self.prefill.tolist()
        self._kv_list = self.kv.tolist()
        self._decode_steps_list = np.maximum(self.gen - 1, 0).tolist()
        self._tokens_list = (self.ctx + self.gen).tolist()
        self._ttft_list = [math.nan] * self.n
        self._charged_while_queued = [False] * self.n
        self._late_heap: list[tuple[float, int]] = []  # (time a queued request can no longer meet the SLO, request index)
        self._e2e_list = [math.nan] * self.n
        self.next_i = 0

    @property
    def ttft(self) -> np.ndarray:
        return np.asarray(self._ttft_list)

    @property
    def e2e(self) -> np.ndarray:
        return np.asarray(self._e2e_list)

    @property
    def done(self) -> bool:
        return self.now_s >= self.episode_end_s

    @property
    def total_warm(self) -> int:
        return len(self.warm_replicas)

    @property
    def total_replicas(self) -> int:
        return len(self.warm_replicas) + len(self.warming_replicas)

    @property
    def waiting(self) -> int:
        """Requests that have not started prefill: the global queue plus every replica's prefill line"""
        return len(self.request_queue) + sum(self._waiting_in_line(r) for r in self.replicas_to_prefill_starts)

    @property
    def prefill_backlog_s(self) -> float:
        """Mean over warm replicas of the seconds until the replica's prefill line clears"""
        if not self.warm_replicas:
            return 0.0
        return sum(max(self.replicas_to_prefill_free_at[r] - self.now_s, 0.0) for r in self.warm_replicas) / self.total_warm

    @property
    def prefill_busy_fraction(self) -> float:
        """Share of the last decision interval that warm replicas' prefill lines were busy, averaged over the replicas warm at its end"""
        if not self.warm_replicas:
            return 0.0
        return self._last_prefill_busy_s / (self.cfg.decision_interval_s * self.total_warm)

    @property
    def kv_occupancy(self) -> float:
        """Share of warm replicas' KV token budget reserved by admitted requests. 1.0 when nothing is warm"""
        if not self.warm_replicas:
            return 1.0
        reserved = sum(self.replicas_to_reserved_tokens[r] for r in self.warm_replicas)
        return reserved / (self.total_warm * self._kv_budget)

    @property
    def in_flight_per_replica(self) -> float:
        """Admitted requests (waiting in a prefill line, prefilling or decoding) plus the global queue, per warm replica"""
        admitted = sum(self.replicas_to_requests[r] for r in self.warm_replicas)
        return (admitted + len(self.request_queue)) / max(self.total_warm, 1)

    def _waiting_in_line(self, rid: int) -> int:
        """Requests in replica rid's prefill line whose prefill has not started by now"""
        starts = self.replicas_to_prefill_starts[rid]
        while starts and starts[0] <= self.now_s:
            starts.popleft()
        return len(starts)

    # replica helpers

    def _new_replica(self, warm: bool) -> None:
        """Create a replica that is either warm now or ready after the cold start"""
        rid = self._next_id
        self._next_id += 1
        self.replicas_to_requests[rid] = 0
        self.replicas_to_kv_sum[rid] = 0.0
        self.replicas_to_reserved_tokens[rid] = 0.0
        self.replicas_to_prefill_free_at[rid] = self.now_s
        self.replicas_to_prefill_starts[rid] = deque()
        if warm:
            self.warm_replicas.append(rid)
        else:
            self.warming_replicas.append((self.now_s + self.cfg.cold_start_s, rid))

    def _delete_replica(self, rid: int) -> None:
        del self.replicas_to_requests[rid], self.replicas_to_kv_sum[rid], self.replicas_to_reserved_tokens[rid]
        del self.replicas_to_prefill_free_at[rid], self.replicas_to_prefill_starts[rid]

    def _least_busy_warm_replica(self) -> int:
        return min(self.warm_replicas, key=self.replicas_to_requests.__getitem__)

    def _has_room(self, rid: int, i: int) -> bool:
        """True if replica rid can admit request i: under the request cap, and its prompt + reply fits in the KV budget"""
        return (self.replicas_to_requests[rid] < self.cfg.max_running_requests
                and self.replicas_to_reserved_tokens[rid] + self._tokens_list[i] <= self._kv_budget)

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

    def _best_replica(self, i: int, t: float) -> int | None:
        """The warm replica with room for request i whose prefill line clears soonest, or None if none has room"""
        with_room = [r for r in self.warm_replicas if self._has_room(r, i)]
        if not with_room:
            return None
        return min(with_room, key=lambda r: (max(self.replicas_to_prefill_free_at[r], t), self.replicas_to_requests[r]))

    def _route(self, i: int, t: float, stats: IntervalStats) -> None:
        """Send a newly arrived request i to the best replica with room, otherwise queue it"""
        rid = self._best_replica(i, t)
        if rid is None:
            self._add_to_global_queue(i)
        else:
            self._start(i, rid, t, stats)

    def _add_to_global_queue(self, i: int) -> None:
        """Put request i at the back of the global queue and note when it can no longer meet the SLO"""
        self.request_queue.append(i)
        heapq.heappush(self._late_heap, (self._arrival_list[i] + self.cfg.slo_ttft_s - self._prefill_list[i], i))

    def _dispatch_from_queue(self, t: float, stats: IntervalStats) -> None:
        """Send queued requests, in FIFO order, to the best replica with room, until the head fits nowhere or the queue is empty"""
        while self.request_queue:
            rid = self._best_replica(self.request_queue[0], t)
            if rid is None:
                return
            self._start(self.request_queue.popleft(), rid, t, stats)

    def _start(self, i: int, rid: int, t: float, stats: IntervalStats) -> None:
        """Admit request i to replica rid at time t"""
        first_token, finish = self._occupy_replica(i, rid, t)
        self._record_latencies(i, first_token, finish, stats)

    def _occupy_replica(self, i: int, rid: int, t: float) -> tuple[float, float]:
        """Put request i in replica rid's prefill line and batch. Return when its first token and its last token are produced"""
        prefill_start = max(t, self.replicas_to_prefill_free_at[rid])
        first_token = prefill_start + self._prefill_list[i]
        self.replicas_to_prefill_free_at[rid] = first_token
        if prefill_start > t:
            self.replicas_to_prefill_starts[rid].append(prefill_start)
        self._prefill_spans.append((rid, prefill_start, first_token))

        batch = self.replicas_to_requests[rid] + 1
        replica_kv = self.replicas_to_kv_sum[rid] + self._kv_list[i]
        if batch > self.cfg.service.fit_max_batch or replica_kv > self.cfg.service.fit_max_kv_sum:
            self._count_out_of_fit_range(1)
        finish = first_token + self._decode_steps_list[i] * self.cfg.service.decode_step_s(batch, replica_kv)
        self.replicas_to_requests[rid] = batch
        self.replicas_to_kv_sum[rid] = replica_kv
        self.replicas_to_reserved_tokens[rid] += self._tokens_list[i]
        heapq.heappush(self.request_completions, (finish, rid, i))
        return first_token, finish

    def _count_out_of_fit_range(self, n: int) -> None:
        """Count timing-formula uses outside the range the formulas were fitted on, warning the first time"""
        if n and not self.out_of_fit_range:
            warnings.warn("a request, decode batch or batch context is outside the range the timing formulas were fitted on; "
                          "its times are extrapolated (see EndpointSimulator.out_of_fit_range)")
        self.out_of_fit_range += n

    def _record_latencies(self, i: int, first_token: float, finish: float, stats: IntervalStats) -> None:
        """Store request i's TTFT and end-to-end latency, and count it as started (and as a violation if TTFT > SLO, unless already charged while queued)"""
        arrival = self._arrival_list[i]
        ttft = first_token - arrival
        self._ttft_list[i] = ttft
        self._e2e_list[i] = finish - arrival
        stats.started += 1
        if ttft > self.cfg.slo_ttft_s and not self._charged_while_queued[i]:
            stats.slo_violations += 1

    # event loop

    def run_interval(self) -> IntervalStats:
        """Process every event up to the end of this decision interval, in time order"""
        stats = IntervalStats()
        t_start = self.now_s
        t_end = min(self.now_s + self.cfg.decision_interval_s, self.episode_end_s)
        stats.replica_seconds = self.total_replicas * (t_end - self.now_s)
        inf = math.inf

        while True:
            t_arrival = self._arrival_list[self.next_i] if self.next_i < self.n else inf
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

        self.now_s = t_end
        stats.slo_violations += self._charge_late_waiters(t_end)
        self._last_prefill_busy_s = self._pop_prefill_busy_s(t_start, t_end)
        return stats

    def _pop_prefill_busy_s(self, t0: float, t1: float) -> float:
        """Prefill seconds warm replicas ran during [t0, t1); prefills that ended by t1 are then forgotten"""
        warm = set(self.warm_replicas)  # draining replicas still clear their lines but no longer count as capacity
        busy = sum(max(min(end, t1) - max(start, t0), 0.0) for rid, start, end in self._prefill_spans if rid in warm)
        self._prefill_spans = [span for span in self._prefill_spans if span[2] > t1]
        return busy

    def _charge_late_waiters(self, t: float) -> int:
        """Count requests still in the global queue that can no longer meet the SLO by time t"""
        charged = 0
        while self._late_heap and self._late_heap[0][0] <= t:
            _, i = heapq.heappop(self._late_heap)
            if math.isnan(self._ttft_list[i]):  # admitted ones are judged by their TTFT at admission
                self._charged_while_queued[i] = True
                charged += 1
        return charged

    def _handle_finish(self, t: float, stats: IntervalStats) -> None:
        """A running request finishes: free its slot and KV tokens, then delete its replica if it was draining and is now empty, or dispatch the queue"""
        _, rid, i = heapq.heappop(self.request_completions)
        self.replicas_to_requests[rid] -= 1
        self.replicas_to_kv_sum[rid] -= self._kv_list[i]
        self.replicas_to_reserved_tokens[rid] -= self._tokens_list[i]
        if self.replicas_to_requests[rid] == 0 and rid not in self.warm_replicas:
            self._delete_replica(rid)
        elif self.request_queue and rid in self.warm_replicas:
            self._dispatch_from_queue(t, stats)

    def _handle_replica_ready(self, t: float, stats: IntervalStats) -> None:
        """A replica finishes its cold start: it becomes warm and the queue is dispatched"""
        _, rid = self.warming_replicas.popleft()
        self.warm_replicas.append(rid)
        self._dispatch_from_queue(t, stats)

    def _handle_arrival(self, t: float, stats: IntervalStats) -> None:
        """A request arrives: count it, then route it, or queue it behind earlier arrivals (FIFO)"""
        i = self.next_i
        self.next_i += 1
        stats.arrivals += 1
        stats.arrival_tokens += self._tokens_list[i]
        if self.request_queue:
            self._add_to_global_queue(i)
        else:
            self._route(i, t, stats)

    # end of episode

    def overdue_waiting(self) -> int:
        """Requests still in the global queue that have already been charged as late"""
        return len(self.overdue_waiting_requests())

    def overdue_waiting_requests(self) -> list[int]:
        """Indices of the requests still in the global queue that have already been charged as late"""
        return [i for i in self.request_queue if self._charged_while_queued[i]]
