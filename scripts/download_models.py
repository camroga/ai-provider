"""
Download and save ML models locally so app can load from disk (no live HuggingFace calls at runtime).

Usage:
    python scripts/download_models.py

Run this once before starting the server.
"""

import os
import torch
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve models/ directory (one level above this script)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

WHISPER_MODEL_ID = "openai/whisper-large-v3"
DONUT_MODEL_ID = "naver-clova-ix/donut-base-finetuned-docvqa"

WHISPER_LOCAL_DIR = MODELS_DIR / "whisper-large-v3"
DONUT_LOCAL_DIR = MODELS_DIR / "donut-base-finetuned-docvqa"


def download_whisper() -> None:
    from huggingface_hub import snapshot_download

    print(f"[whisper] Downloading {WHISPER_MODEL_ID} …")
    # Download directly to disk without loading weights into RAM
    snapshot_download(
        repo_id=WHISPER_MODEL_ID,
        local_dir=WHISPER_LOCAL_DIR,
        local_dir_use_symlinks=False,  # copy actual files, not symlinks
    )
    print(f"[whisper] Saved to {WHISPER_LOCAL_DIR}")


def download_donut() -> None:
    from huggingface_hub import snapshot_download

    print(f"[donut] Downloading {DONUT_MODEL_ID} …")
    # Download directly to disk without loading weights into RAM
    snapshot_download(
        repo_id=DONUT_MODEL_ID,
        local_dir=DONUT_LOCAL_DIR,
        local_dir_use_symlinks=False,
    )
    print(f"[donut] Saved to {DONUT_LOCAL_DIR}")


if __name__ == "__main__":
    download_whisper()
    download_donut()
    print("\nAll models downloaded successfully.")
