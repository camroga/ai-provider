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

_WHISPER_LOCAL_DIR = str(_MODELS_DIR / "whisper-large-v3")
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
    whisper_pipeline : transformers.Pipeline
        Whisper ASR pipeline loaded from local disk.
    donut_processor : transformers.DonutProcessor
        Donut processor loaded from local disk.
    donut_model : transformers.VisionEncoderDecoderModel
        Donut model loaded from local disk, moved to the best device.
    device : str
        Active compute device ('cuda', 'mps', or 'cpu').
    """

    def __init__(self) -> None:
        self.device: str = ""
        self.whisper_pipeline: Any = None
        self.donut_processor: Any = None
        self.donut_model: Any = None
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Load all models from local disk.  Call once during application startup.
        Calling more than once is a no-op.
        """
        if self._initialized:
            return

        self.device = _resolve_device()
        logger.info(f"[ModelRegistry] Using device: {self.device}")

        self._load_whisper()
        self._load_donut()

        self._initialized = True
        logger.info("[ModelRegistry] All models loaded and ready.")

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load_whisper(self) -> None:
        from transformers import (
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
            pipeline as hf_pipeline,
        )

        logger.info(f"[ModelRegistry] Loading Whisper from {_WHISPER_LOCAL_DIR} …")
        torch_dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32

        # Load model + processor explicitly so local absolute paths are accepted.
        # The pipeline() helper routes the path through HF Hub validation which
        # rejects filesystem paths — loading components directly bypasses that.
        whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            _WHISPER_LOCAL_DIR,
            torch_dtype=torch_dtype,
            local_files_only=True,
        ).to(self.device)

        whisper_processor = AutoProcessor.from_pretrained(
            _WHISPER_LOCAL_DIR,
            local_files_only=True,
        )

        self.whisper_pipeline = hf_pipeline(
            "automatic-speech-recognition",
            model=whisper_model,
            tokenizer=whisper_processor.tokenizer,
            feature_extractor=whisper_processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=self.device,
        )
        logger.info("[ModelRegistry] Whisper pipeline ready.")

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
