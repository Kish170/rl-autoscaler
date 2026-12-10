"""Download the raw data

    * Azure LLM Inference Trace 2024 (code and conversation, 1 week each)
    * Vidur's A100 profiling data for Llama-3-8B (mlp.csv, attention.csv)

Usage:
    * python scripts/download_traces.py

Notes:
    * Azure files land in data/raw/ and Vidur files in data/raw/vidur/
    * Files that already exist are skipped, so it is safe to rerun
"""
from pathlib import Path
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024"
# Pinned to one Vidur commit (the version these profiles were downloaded from), so reruns
# always fetch identical files even if Vidur's main branch changes
VIDUR_COMMIT = "abae7f63aa857300f5cdc6f5e0d27860cd24721b"
VIDUR = f"https://raw.githubusercontent.com/microsoft/vidur/{VIDUR_COMMIT}/data/profiling/compute/a100/meta-llama/Meta-Llama-3-8B"
FILES = [
    (f"{AZURE}/AzureLLMInferenceTrace_code_1week.csv", RAW / "AzureLLMInferenceTrace_code_1week.csv"),
    (f"{AZURE}/AzureLLMInferenceTrace_conv_1week.csv", RAW / "AzureLLMInferenceTrace_conv_1week.csv"),
    (f"{VIDUR}/mlp.csv", RAW / "vidur" / "mlp.csv"),
    (f"{VIDUR}/attention.csv", RAW / "vidur" / "attention.csv"),
]


def download(url: str, out: Path) -> None:
    """Fetch url to out, through a .part file so an interrupted download is never mistaken for a complete one"""
    if out.exists():
        print(f"{out.name} already present, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as request:
        request.raise_for_status()
        total = int(request.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in request.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{out.name}: {done / total:6.1%}", end="", flush=True)
    tmp.rename(out)
    print(f"\nsaved {out}")


def main():
    for url, out in FILES:
        download(url, out)


if __name__ == "__main__":
    main()
