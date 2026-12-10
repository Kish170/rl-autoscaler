# RL autoscaling for LLM inference

COMP 3106 term project (Kishan Rajagunathas, Neelaksh Gupta).

Every 30 seconds an autoscaler decides whether to remove, keep or add one replica of a Llama-3-8B endpoint on A100 GPUs, serving a week of real request traffic. We compare two reinforcement-learning agents (tabular Q-learning and PPO) against static fleets, the Kubernetes Horizontal Pod Autoscaler (default and tuned) and a perfect-foresight oracle. The goal is to find when and why RL helps, not to prove that it wins.

## What is in the repo

| Path | Contents |
|---|---|
| `autoscaler/simulator.py` | Event-driven, per-request simulator of the endpoint: serial prefill per replica, batched decode, KV-cache admission, cold starts |
| `autoscaler/env.py` | Gymnasium environment: 11-feature observation, actions remove / hold / add, reward = -(replica cost + SLO weight x late requests + churn cost) |
| `autoscaler/policies.py`, `autoscaler/oracle.py` | Static fleets, the HPA, and the perfect-foresight oracle (dynamic programming over the day, replayed through the simulator) |
| `agents/qlearning.py`, `agents/ppo.py` | The two RL agents |
| `autoscaler/evaluation.py` | Reference policy set, statistics and result tables |
| `autoscaler/trace.py`, `metrics.py`, `fixed_fleet.py`, `sizing.py`, `tuning.py`, `calibration.py` | Trace loading, per-day metrics, fixed-fleet runs and their cache, static sizing, tuning helpers, reading and writing `calibration.json` |
| `autoscaler/calibration.json` | Every measured or tuned number the comparison depends on (SLO threshold, static sizes, tuned HPA, SLO weights, agent settings, headline weights), most stamped with the code they were measured with |
| `autoscaler/service_model.json` | Request timing formulas fitted to Vidur's A100 profiles |
| `scripts/` | One script per pipeline step (below) |
| `tests/` | `python -m pytest -q` |

## Data

- **Traffic:** Azure LLM Inference Trace 2024, one week each of the code and conversation services. The code trace is split by day: days 0-3 train, day 4 validation (every tuning choice), days 5-6 test (used only for the final evaluation, with every policy frozen). The conversation trace is only used to test transfer, on its weekdays (days 1-5; it starts on a Sunday).
- **Timings:** Vidur's per-layer A100 profiles for Llama-3-8B.

## Setup

```bash
git clone https://github.com/Kish170/rl-autoscaler.git
cd rl-autoscaler
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python scripts/download_traces.py      # Azure traces -> data/raw/, Vidur profiles -> data/raw/vidur/
python scripts/prepare_traces.py       # -> data/processed/code.parquet, conv.parquet
```

Python 3.12 or later (developed on 3.13). Outputs go to `results/` (not committed); the main table is `results/eval_summary.csv`, figures are in `results/figures/`.

## Reproducing the results

`autoscaler/calibration.json` already holds every measured and tuned setting and the chosen headline weights, so after setup only the cache, training and evaluation are needed:

```bash
python scripts/build_fixed_fleet_cache.py      # fixed-fleet runs the oracle plans from
python scripts/train_qlearning.py              # 6 SLO weights x 3 seeds
python scripts/train_ppo.py
python scripts/train_qlearning.py --slo-weight 1 --seeds 3 4       # 2 more seeds at each headline weight
python scripts/train_ppo.py --slo-weight 0.032 --seeds 3 4
python scripts/evaluate.py data/processed/code.parquet            # main results, test days 5-6
python scripts/plot_tradeoff.py
```

To rebuild the calibration as well, run these first, in order (each writes its section of `calibration.json`):

```bash
python scripts/measure_slo.py                  # SLO threshold
python scripts/build_fixed_fleet_cache.py
python scripts/size_statics.py                 # static fleets and replica cap
python scripts/tune_hpa.py
python scripts/sweep_lambda.py                 # SLO weights for training
python scripts/tune_qlearning.py
python scripts/tune_ppo.py
# train as above (first 3 commands), then choose the headline weights on validation day 4:
python scripts/evaluate.py data/processed/code.parquet --days 4 --out results/eval_validation.csv
python scripts/choose_headline.py
```

Variants use the same runner with every policy frozen:

```bash
python scripts/evaluate.py data/processed/conv.parquet --out results/eval_conv.csv      # transfer
python scripts/evaluate.py data/processed/code.parquet --cold-start 300 --out results/eval_cold300.csv
python scripts/evaluate.py data/processed/code.parquet --time-scale 1.25 --out results/eval_ts1.25.csv
python scripts/plot_tradeoff.py --results results/eval_cold300.csv
```

Run training and tuning scripts one at a time: they use all cores and several GB of memory.

## Results

Test days 5-6 of the code trace, each policy at its headline setting. Agents: mean ± 95% interval over 5 training seeds. A request is late if its time to first token exceeds 1.52 s; a policy meets the SLO if at most 5% of requests are late. Each RL agent and the oracle trade cost against lateness through an SLO weight; the headline setting is the cheapest weight that meets the SLO on validation day 4, averaged over seeds. The oracle minimizes that cost-plus-lateness objective, not lateness alone, which is why the default HPA can be slightly less late.

| Policy | Late | Worst hour | Replica-minutes / day | Replicas added or removed / day |
|---|---|---|---|---|
| Oracle (perfect foresight) | 0.51% | 2.4% | 17,008 | 260 |
| Default HPA | 0.49% | 5.6% | 18,511 | 201 |
| Tuned HPA | 1.96% | 12.4% | 16,973 | 85 |
| PPO | 2.29% ± 0.63 | 14.4% | 17,195 ± 388 | 1,385 |
| Q-learning | 1.70% ± 1.94 | 16.2% | 22,759 ± 2,184 | 1,001 |
| Static, sized for peak (22) | 6.31% | 35.1% | 31,680 | 0 |
| Static, sized for average (8) | 77.2% | 100% | 11,520 | 0 |

- PPO matches the tuned HPA on lateness and cost (within seed noise) but scales about 16x as often; Q-learning costs about a third more
- The oracle has about 4x fewer late requests than the tuned HPA at the same cost. Limiting it to one replica per decision, like the agents, changes almost nothing (0.50% late, 17,027 replica-minutes), so the headroom comes from knowing future traffic, which neither agent sees
- On the conversation trace (transfer, never trained on), the tuned HPA costs about 3% more than the oracle; PPO stays on time but costs about a fifth more than the tuned HPA (a quarter more than the oracle); Q-learning misses the SLO on average (13.3% ± 24.5 late), with seeds ranging from almost never late to more than half late on most days
- With every policy frozen, a longer cold start (300 s instead of 120 s) hurts the reactive policies most: PPO rises to 6.2% late and the tuned HPA to 3.2%, while the oracle, which can add replicas ahead of time, stays at 0.6%. With 25% slower service, every policy misses the SLO, because at peak even 28 replicas are not enough (the oracle is 11.7% late; static peak 47%)
