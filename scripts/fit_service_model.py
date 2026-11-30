"""Fit the request-timing formulas in ServiceConfig to Vidur's A100 profiling data.

Vidur times every operation (MLP and Attention) of ONE transformer layer (Llama-3-8B has 32 identical layers), in milliseconds under different batches and context sizes:
    * mlp.csv: dense math, indexed by num_tokens in the GPU pass
    * attention.csv: attention, indexed by batch_size, kv_cache_size (context so far), prefill_chunk_size and is_prefill

Whole-model time for one pass = 32 * (mlp time + attention time). There are two parts to the service model:
    * prefill(ctx): one request reads its whole prompt in one pass -> fit c0 + c1*ctx + c2*ctx^2
    * decode_step(B, K_sum) : B requests each produce one token, total context K_sum -> fit c0 + c1*B + c2*K_sum

Usage: python scripts/fit_service_model.py [--max-batch N] [--max-context N]

Notes:
    * Reads the Vidur CSVs from data/raw/vidur/ (fetched by download_traces.py)
    * Prints the coefficients to paste into ServiceConfig, with fit errors
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

N_LAYERS = 32
VIDUR_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "vidur"


def op_time_ms(df: pd.DataFrame) -> pd.Series:
    """Sum of the median time of every profiled operation in a row"""
    cols = [col for col in df.columns if col.startswith("time_stats.") and col.endswith(".median")]
    return df[cols].sum(axis=1)


def fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares on relative error (weights 1/y), so small and large cases count equally"""
    weight = 1.0 / y
    coef, *_ = np.linalg.lstsq(X * weight[:, None], y * weight, rcond=None)
    rel_err = np.abs(X @ coef - y) / y
    return coef, rel_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-context", type=int, default=8192, help="largest prompt/context to fit over")
    parser.add_argument("--max-batch", type=int, default=128, help="largest decode batch to fit over")
    args = parser.parse_args()

    mlp = pd.read_csv(VIDUR_DIR / "mlp.csv")
    att = pd.read_csv(VIDUR_DIR / "attention.csv")
    mlp = mlp[mlp.num_tensor_parallel_workers == 1].assign(ms=op_time_ms).sort_values("num_tokens")
    att = att[att.num_tensor_parallel_workers == 1].assign(ms=op_time_ms)

    def mlp_ms(n):
        return np.interp(n, mlp.num_tokens, mlp.ms)

    # prefill: one request, empty cache, prompt of `prefill_chunk_size` tokens
    prefill = att[att.is_prefill & (att.kv_cache_size == 0) & (att.prefill_chunk_size <= args.max_context)]
    ctx = prefill.prefill_chunk_size.to_numpy(dtype=float)
    y = N_LAYERS * (mlp_ms(ctx) + prefill.ms.to_numpy()) / 1000
    prefill_coef, prefill_err = fit(np.c_[np.ones_like(ctx), ctx, ctx ** 2], y)

    # decode: batch of B requests, each with `kv_cache_size` tokens of context
    decode = att[~att.is_prefill & (att.batch_size <= args.max_batch) & (att.kv_cache_size <= args.max_context)]
    B = decode.batch_size.to_numpy(dtype=float)
    K_sum = B * decode.kv_cache_size.to_numpy(dtype=float)
    y = N_LAYERS * (mlp_ms(B) + decode.ms.to_numpy()) / 1000
    decode_coef, decode_err = fit(np.c_[np.ones_like(B), B, K_sum], y)      
    
    print(f"prefill: {len(ctx)} points, median error {np.median(prefill_err):.1%}, max {prefill_err.max():.1%}")
    print(f"decode: {len(B)} points, median error {np.median(decode_err):.1%}, 95th pct {np.quantile(decode_err, 0.95):.1%}\n")
    print("ServiceConfig values:")
    for name, v in zip(["prefill_c0_s", "prefill_c1_s", "prefill_c2_s"], prefill_coef):
        print(f"    {name}: float = {v:.3e}")
    for name, v in zip(["decode_c0_s", "decode_c1_s", "decode_c2_s"], decode_coef):
        print(f"    {name}: float = {v:.3e}")
    print("\nexamples:")
    for n in (500, 2511, 8000):
        print(f"  prefill {n:5d} tokens       = {1000 * (prefill_coef @ [1, n, n * n]):6.1f} ms")
    for b, k in ((1, 512), (32, 2048), (128, 4096)):
        print(f"  decode step batch {b:3d}, ctx {k:4d} = {1000 * (decode_coef @ [1, b, b * k]):6.1f} ms")


if __name__ == "__main__":
    main()
