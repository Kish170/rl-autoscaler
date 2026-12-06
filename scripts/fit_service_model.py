"""Fit the request-timing formulas in ServiceConfig to Vidur's A100 profiling data

Vidur times every operation (MLP and Attention) of ONE transformer layer (Llama-3-8B has 32 identical layers), in milliseconds under different batches and context sizes:
    * mlp.csv: dense math, indexed by num_tokens in the GPU pass
    * attention.csv: attention, indexed by batch_size, kv_cache_size (context so far), prefill_chunk_size and is_prefill

Whole-model time for one pass = 32 * (mlp time + attention time). There are two parts to the service model:
    * prefill(ctx): one request reads its whole prompt in one pass -> fit c0 + c1*ctx + c2*ctx^2
    * decode_step(B, K_sum) : B requests each produce one token, total context K_sum -> fit c0 + c1*B + c2*K_sum

Usage: python scripts/fit_service_model.py [--max-batch N] [--max-context N]

Notes:
    * Reads the Vidur CSVs from data/raw/vidur/ (fetched by download_traces.py)
    * Writes the coefficients, the fitted range and the fit errors to autoscaler/service_model.json, which config.py loads as the ServiceConfig defaults
    * Default range: batches up to 256 (the per-replica cap on running requests) and contexts up to 13,312 tokens (the largest prompt + reply)
    * Vidur profiled large decode batches only with short contexts, so the decode formula's real limit is the total context in a batch
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

N_LAYERS = 32
REPO = Path(__file__).resolve().parents[1]
VIDUR_DIR = REPO / "data" / "raw" / "vidur"
OUT_PATH = REPO / "autoscaler" / "service_model.json"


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


def print_worst(label: str, inputs: pd.DataFrame, actual_s: np.ndarray, fitted_s: np.ndarray, rel_err: np.ndarray, n: int = 5):
    """Print the n distinct inputs with the largest relative error (Vidur repeats some profiled rows)"""
    print(f"{label}: largest relative errors")
    shown = set()
    for i in np.argsort(rel_err)[::-1]:
        row = ", ".join(f"{col}={inputs.iloc[i][col]:g}" for col in inputs.columns)
        if row in shown:
            continue
        shown.add(row)
        print(f"    {row}: actual {1000 * actual_s[i]:7.2f} ms, fitted {1000 * fitted_s[i]:7.2f} ms, error {rel_err[i]:.1%}")
        if len(shown) == n:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-context", type=int, default=13312, help="largest prompt/context to fit over")
    parser.add_argument("--max-batch", type=int, default=256, help="largest decode batch to fit over")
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
    prefill_y = N_LAYERS * (mlp_ms(ctx) + prefill.ms.to_numpy()) / 1000
    prefill_X = np.c_[np.ones_like(ctx), ctx, ctx ** 2]
    prefill_coef, prefill_err = fit(prefill_X, prefill_y)

    # decode: batch of B requests, each with `kv_cache_size` tokens of context
    decode = att[~att.is_prefill & (att.batch_size <= args.max_batch) & (att.kv_cache_size <= args.max_context)]
    B = decode.batch_size.to_numpy(dtype=float)
    K_sum = B * decode.kv_cache_size.to_numpy(dtype=float)
    decode_y = N_LAYERS * (mlp_ms(B) + decode.ms.to_numpy()) / 1000
    decode_X = np.c_[np.ones_like(B), B, K_sum]
    decode_coef, decode_err = fit(decode_X, decode_y)

    service_model = {
        "fit_range": {"max_batch": args.max_batch, "max_context": args.max_context, "max_kv_sum": int(K_sum.max())},
        "prefill": {
            "c0_s": prefill_coef[0], "c1_s": prefill_coef[1], "c2_s": prefill_coef[2],
            "points": len(ctx), "median_rel_err": np.median(prefill_err), "max_rel_err": prefill_err.max(),
        },
        "decode": {
            "c0_s": decode_coef[0], "c1_s": decode_coef[1], "c2_s": decode_coef[2],
            "points": len(B), "median_rel_err": np.median(decode_err), "p95_rel_err": np.quantile(decode_err, 0.95),
        },
    }
    OUT_PATH.write_text(json.dumps(service_model, indent=2) + "\n")

    print(f"prefill: {len(ctx)} points, median error {np.median(prefill_err):.1%}, max {prefill_err.max():.1%}")
    print(f"decode: {len(B)} points, median error {np.median(decode_err):.1%}, 95th pct {np.quantile(decode_err, 0.95):.1%}\n")
    print_worst("prefill", prefill[["prefill_chunk_size"]], prefill_y, prefill_X @ prefill_coef, prefill_err)
    print_worst("decode", decode[["batch_size", "kv_cache_size"]], decode_y, decode_X @ decode_coef, decode_err)
    print(f"\nwrote {OUT_PATH.relative_to(REPO)}")
    print("\nexamples:")
    for n in (500, 2511, 8000):
        print(f"  prefill {n:5d} tokens       = {1000 * (prefill_coef @ [1, n, n * n]):6.1f} ms")
    for b, k in ((1, 512), (32, 2048), (128, 4096)):
        print(f"  decode step batch {b:3d}, ctx {k:4d} = {1000 * (decode_coef @ [1, b, b * k]):6.1f} ms")


if __name__ == "__main__":
    main()
