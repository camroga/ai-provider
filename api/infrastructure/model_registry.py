"""
Infrastructure layer — Model Registry.

Loads all ML models from the local `models/` directory once at application
startup and exposes them as typed attributes. No model is ever downloaded
from HuggingFace at runtime.
"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent  # repo root
_MODELS_DIR = _ROOT_DIR / "models"
_VOSK_LOCAL_DIR = str(_MODELS_DIR / "vosk-model-small-es-0.42")


def _resolve_device() -> str:
    """Returns the best available device string."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModelRegistry:
    """
    Holds pre-loaded models for all services.
    """

    def __init__(self) -> None:
        self._device: str = ""
        self._vosk_model: Any = None
        self._paddle_ocr: Any = None

    @property
    def device(self) -> str:
        """Get the compute device, resolving it if necessary."""
        if not self._device:
            self._device = _resolve_device()
            logger.info(f"[ModelRegistry] Using device: {self._device}")
        return self._device

    def get_vosk_model(self) -> Any:
        """Lazy load and return the Vosk model."""
        if self._vosk_model is None:
            from vosk import Model as VoskModel
            logger.info(f"[ModelRegistry] Loading Vosk model from {_VOSK_LOCAL_DIR} …")
            if not Path(_VOSK_LOCAL_DIR).exists():
                raise FileNotFoundError(f"Vosk model not found at {_VOSK_LOCAL_DIR}")
            self._vosk_model = VoskModel(_VOSK_LOCAL_DIR)
            logger.info("[ModelRegistry] Vosk model ready.")
        return self._vosk_model

    def get_paddle_ocr(self) -> Any:
        """Lazy load and return the PaddleOCR instance."""
        if self._paddle_ocr is None:
            from imgutils.ocr import ocr
            logger.info("[ModelRegistry] deepghs/paddleocr (ONNX) ready.")
            self._paddle_ocr = ocr
        return self._paddle_ocr


# Singleton instance
model_registry = ModelRegistry()
