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
_DONUT_LOCAL_DIR = str(_MODELS_DIR / "donut-base-finetuned-docvqa")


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
    donut_processor : transformers.DonutProcessor
        Donut processor loaded from local disk.
    donut_model : transformers.VisionEncoderDecoderModel
        Donut model loaded from local disk, moved to the best device.
    device : str
        Active compute device ('cuda', 'mps', or 'cpu').
    """

    def __init__(self) -> None:
        self.device: str = ""
        self.vosk_model: Any = None
        self.donut_processor: Any = None
        self.donut_model: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_vosk_model(self) -> Any:
        """Lazy load and return the Vosk model."""
        if self.vosk_model is None:
            self._load_vosk()
            
        return self.vosk_model

    def get_donut_model(self) -> tuple[Any, Any]:
        """Lazy load and return the Donut processor and model."""
        if not self.device:
            self.device = _resolve_device()
            logger.info(f"[ModelRegistry] Using device: {self.device}")
            
        if self.donut_processor is None or self.donut_model is None:
            self._load_donut()
            
        return self.donut_processor, self.donut_model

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

    def _load_donut(self) -> None:
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        logger.info(f"[ModelRegistry] Loading Donut from {_DONUT_LOCAL_DIR} …")
        self.donut_processor = DonutProcessor.from_pretrained(
            _DONUT_LOCAL_DIR, local_files_only=True
        )
        self.donut_model = VisionEncoderDecoderModel.from_pretrained(
            _DONUT_LOCAL_DIR, local_files_only=True
        )
        self.donut_model.to(self.device)
        self.donut_model.eval()
        logger.info("[ModelRegistry] Donut model ready.")


# ---------------------------------------------------------------------------
# Singleton — imported by routers and main.py
# ---------------------------------------------------------------------------
model_registry = ModelRegistry()
