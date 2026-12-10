"""Convert the raw Azure trace CSVs into compact per-request parquet files

Output columns: timestamp (UTC, microseconds), context_tokens, generated_tokens

Usage:
    * python scripts/prepare_traces.py

Notes:
    * Reads data/raw/AzureLLMInferenceTrace_<trace>_1week.csv (fetched by download_traces.py), writes data/processed/<trace>.parquet
    * One row per request, sorted by arrival
    * Same information as the CSV, but typed, compressed and ~10x faster to load
"""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TRACES = ("code", "conv")


def prepare(src: Path, dst: Path) -> pd.DataFrame:
    df = pd.read_csv(src, dtype={"ContextTokens": "int32", "GeneratedTokens": "int32"})
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["TIMESTAMP"], format="ISO8601", utc=True),
        "context_tokens": df["ContextTokens"],
        "generated_tokens": df["GeneratedTokens"],
    }).sort_values("timestamp", kind="stable")
    out.to_parquet(dst, index=False)
    print(f"{dst.name}: {len(out):,} requests, {out.timestamp.iloc[0]} -> {out.timestamp.iloc[-1]}")
    return out


def main():
    for name in TRACES:
        prepare(DATA / "raw" / f"AzureLLMInferenceTrace_{name}_1week.csv", DATA / "processed" / f"{name}.parquet")


if __name__ == "__main__":
    main()
