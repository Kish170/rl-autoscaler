"""Convert a raw Azure trace CSV into a compact per-request parquet file

Output columns: timestamp (UTC, microseconds), context_tokens, generated_tokens

Usage: python scripts/prepare_traces.py (data/raw/AzureLLMInferenceTrace_code_1week.csv or data/raw/AzureLLMInferenceTrace_conv_1week.csv) 
    (data/processed/code.parquet or data/processed/conv.parquet)

Notes:
    * One row per request, sorted by arrival
    * Same information as the CSV, but typed, compressed and ~10x faster to load
"""
import argparse
import pandas as pd


def prepare(src: str, dst: str) -> pd.DataFrame:
    df = pd.read_csv(src, dtype={"ContextTokens": "int32", "GeneratedTokens": "int32"})
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["TIMESTAMP"], format="ISO8601", utc=True),
        "context_tokens": df["ContextTokens"],
        "generated_tokens": df["GeneratedTokens"],
    }).sort_values("timestamp", kind="stable")
    out.to_parquet(dst, index=False)
    print(f"{dst}: {len(out):,} requests, {out.timestamp.iloc[0]} -> {out.timestamp.iloc[-1]}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    args = parser.parse_args()
    prepare(args.src, args.dst)