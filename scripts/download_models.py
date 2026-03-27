import os
import zipfile
from pathlib import Path

import requests
from huggingface_hub import snapshot_download

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Set HF_HOME so models are downloaded into our models/ folder
os.environ["HF_HOME"] = str(MODELS_DIR)

VOSK_MODEL_NAME = "vosk-model-small-es-0.42"
VOSK_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
PADDLE_REPO = "deepghs/paddleocr"


def download_vosk():
    """Download and extract Vosk model if not present."""
    local_dir = MODELS_DIR / VOSK_MODEL_NAME
    if local_dir.exists():
        print(f"-> Vosk model already exists: {VOSK_MODEL_NAME}")
        return

    print(f"-> Downloading Vosk model: {VOSK_MODEL_NAME}...")
    zip_path = MODELS_DIR / f"{VOSK_MODEL_NAME}.zip"
    
    with requests.get(VOSK_URL, stream=True) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    
    print(f"-> Extracting {VOSK_MODEL_NAME}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(MODELS_DIR)
    zip_path.unlink()


def download_paddle():
    """Download PaddleOCR ONNX models from HuggingFace."""
    print(f"-> Syncing PaddleOCR models from {PADDLE_REPO}...")
    snapshot_download(repo_id=PADDLE_REPO, local_dir_use_symlinks=False)


if __name__ == "__main__":
    print(f"Syncing models to {MODELS_DIR}...")
    download_vosk()
    download_paddle()
    print("\nInitialization complete.")
