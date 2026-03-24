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
    from transformers import pipeline

    print(f"[whisper] Downloading {WHISPER_MODEL_ID} …")
    # Instantiate pipeline so all weights / configs are fetched
    pipe = pipeline(
        "automatic-speech-recognition",
        model=WHISPER_MODEL_ID,
        torch_dtype=torch.float32,  # fp32 for safe serialization across devices
    )
    pipe.model.save_pretrained(WHISPER_LOCAL_DIR)
    pipe.tokenizer.save_pretrained(WHISPER_LOCAL_DIR)
    pipe.feature_extractor.save_pretrained(WHISPER_LOCAL_DIR)
    print(f"[whisper] Saved to {WHISPER_LOCAL_DIR}")


def download_donut() -> None:
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    print(f"[donut] Downloading {DONUT_MODEL_ID} …")
    processor = DonutProcessor.from_pretrained(DONUT_MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(DONUT_MODEL_ID)
    processor.save_pretrained(DONUT_LOCAL_DIR)
    model.save_pretrained(DONUT_LOCAL_DIR)
    print(f"[donut] Saved to {DONUT_LOCAL_DIR}")


if __name__ == "__main__":
    download_whisper()
    download_donut()
    print("\nAll models downloaded successfully.")
