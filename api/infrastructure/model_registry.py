"""
Infrastructure layer — Model Registry.

Loads all ML models from the local `models/` directory once at application
startup and exposes them as typed attributes. No model is ever downloaded
from HuggingFace at runtime.
"""

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent  # repo root
_MODELS_DIR = _ROOT_DIR / "models"
# Using vosk-model-small-es-0.42
_VOSK_LOCAL_DIR = str(_MODELS_DIR / "vosk-model-small-es-0.42")
_PADDLE_DET_DIR = str(_MODELS_DIR / "PP-OCRv3_mobile_det")
_PADDLE_REC_DIR = str(_MODELS_DIR / "PP-OCRv3_mobile_rec")


def _resolve_device() -> str:
    """Returns the best available device string."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModelRegistry:
    """
    Holds pre-loaded models for all services.

    Attributes
    ----------
    vosk_model : vosk.Model
        Vosk model loaded from local disk.
    paddle_ocr : paddleocr.PaddleOCR
        PaddleOCR instance configured with local models.
    device : str
        Active compute device ('cuda', 'mps', or 'cpu').
    """

    def __init__(self) -> None:
        self.device: str = ""
        self.vosk_model: Any = None
        self.paddle_ocr: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_vosk_model(self) -> Any:
        """Lazy load and return the Vosk model."""
        if self.vosk_model is None:
            self._load_vosk()
            
        return self.vosk_model

    def get_paddle_ocr(self) -> Any:
        """Lazy load and return the PaddleOCR instance."""
        if not self.device:
            self.device = _resolve_device()
            logger.info(f"[ModelRegistry] Using device: {self.device}")
            
        if self.paddle_ocr is None:
            self._load_paddle_ocr()
            
        return self.paddle_ocr

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load_vosk(self) -> None:
        from vosk import Model as VoskModel

        logger.info(f"[ModelRegistry] Loading Vosk model from {_VOSK_LOCAL_DIR} …")
        if not Path(_VOSK_LOCAL_DIR).exists():
            logger.error(f"[ModelRegistry] Vosk model directory not found: {_VOSK_LOCAL_DIR}")
            raise FileNotFoundError(f"Vosk model directory not found: {_VOSK_LOCAL_DIR}")
            
        self.vosk_model = VoskModel(_VOSK_LOCAL_DIR)
        logger.info("[ModelRegistry] Vosk model ready.")

    def _load_paddle_ocr(self) -> None:
        from paddleocr import PaddleOCR

        logger.info("[ModelRegistry] Loading PaddleOCR models …")
        use_gpu = self.device in ["cuda", "mps"]
        
        self.paddle_ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv3_mobile_det",
            text_detection_model_dir=_PADDLE_DET_DIR,
            text_recognition_model_name="PP-OCRv3_mobile_rec",
            text_recognition_model_dir=_PADDLE_REC_DIR,
            lang="en"
        )
        logger.info("[ModelRegistry] PaddleOCR ready.")


# ---------------------------------------------------------------------------
# Singleton — imported by routers and main.py
# ---------------------------------------------------------------------------
model_registry = ModelRegistry()
