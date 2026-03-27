"""
Download and save ML models locally so app can load from disk (no live HuggingFace calls at runtime).

Usage:
    python scripts/download_models.py

Run this once before starting the server.
"""

import os
import zipfile
import requests
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve models/ directory (one level above this script)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Set HF_HOME so models are downloaded into our models/ folder
os.environ["HF_HOME"] = str(MODELS_DIR)

# Using vosk-model-small-es-0.42
VOSK_MODEL_NAME = "vosk-model-small-es-0.42"
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
VOSK_LOCAL_DIR = MODELS_DIR / VOSK_MODEL_NAME

# deepghs/paddleocr (ONNX)
PADDLE_ONNX_REPO = "deepghs/paddleocr"


def download_vosk() -> None:
    if VOSK_LOCAL_DIR.exists():
        print(f"[vosk] Model already exists at {VOSK_LOCAL_DIR}")
        return

    print(f"[vosk] Downloading {VOSK_MODEL_NAME} from {VOSK_MODEL_URL} …")
    zip_path = MODELS_DIR / f"{VOSK_MODEL_NAME}.zip"
    
    response = requests.get(VOSK_MODEL_URL, stream=True)
    response.raise_for_status()
    
    with open(zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    print(f"[vosk] Extracting to {MODELS_DIR} …")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(MODELS_DIR)
    
    os.remove(zip_path)
    print(f"[vosk] Saved to {VOSK_LOCAL_DIR}")


def download_paddle_ocr() -> None:
    from huggingface_hub import snapshot_download

    print(f"[paddle] Downloading ONNX models from {PADDLE_ONNX_REPO} …")
    # With HF_HOME set, this will download into models/hub/
    snapshot_download(
        repo_id=PADDLE_ONNX_REPO,
        local_dir_use_symlinks=False,
    )
    print(f"[paddle] Models cached in {MODELS_DIR}")


if __name__ == "__main__":
    download_vosk()
    download_paddle_ocr()
    print("\nAll models downloaded successfully.")
