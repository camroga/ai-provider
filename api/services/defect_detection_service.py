"""
Service layer — Defect Detection Service.

Pure business logic: no model loading here.
The Faster R-CNN detector is injected at construction time from the
ModelRegistry.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Reject images larger than this (width * height) before decoding pixels.
# 4096 * 4096 = 16.7 MP covers consumer/surface-camera photos; anything above
# is almost certainly a decompression-bomb style upload.
MAX_IMAGE_PIXELS = 4096 * 4096

DEFAULT_SCORE_THRESHOLD = 0.5
SCORE_THRESHOLD_ENV = "DEFECT_SCORE_THRESHOLD"


class ImageTooLargeError(ValueError):
    """Raised when an uploaded image exceeds the allowed pixel budget."""

# Class mapping used during training (see models/pruning/defect_detection.ipynb).
# Index 0 is the Faster R-CNN background class and is not a defect.
ID_TO_CLASS: dict[int, str] = {
    0: "background",
    1: "crazing",
    2: "inclusion",
    3: "patches",
    4: "pitted_surface",
    5: "rolled-in_scale",
    6: "scratches",
}

NO_DEFECT_CLASS = "no_defect"


class DefectDetectionService:
    """
    Service handling business logic for surface defect detection.

    Parameters
    ----------
    model : Any
        Pre-loaded Faster R-CNN detector (injected by the DI layer). The model
        must already be in eval mode (``DefectDetector.from_checkpoint`` sets it
        once at load time); this service never flips train/eval per request because it
        is called from worker threads.
    device : str
        Compute device the model lives on.
    score_threshold : float | None
        Minimum confidence for a predicted box to be reported. When ``None``
        the value is read from the ``DEFECT_SCORE_THRESHOLD`` env var
        (default 0.5).
    max_pixels : int
        Reject images whose width * height exceeds this before decoding pixels.
    max_concurrency : int
        Bound on simultaneous forward passes. Faster R-CNN on CPU saturates all
        cores, so >1 buys throughput only by slowing every request.
    """

    def __init__(
        self,
        model: Any,
        device: str = "cpu",
        score_threshold: float | None = None,
        max_pixels: int = MAX_IMAGE_PIXELS,
        max_concurrency: int = 1,
    ) -> None:
        self._model = model
        self._device = device
        if score_threshold is None:
            score_threshold = float(os.getenv(SCORE_THRESHOLD_ENV, DEFAULT_SCORE_THRESHOLD))
        self._score_threshold = score_threshold
        self._max_pixels = max_pixels
        self._inference_slots = threading.BoundedSemaphore(max(1, int(max_concurrency)))

    @property
    def score_threshold(self) -> float:
        return self._score_threshold

    def warmup(self) -> None:
        """Run one dummy forward pass so the first request skips lazy init."""
        import time

        import torch

        dummy = torch.zeros((3, 64, 64), dtype=torch.float32)
        started = time.perf_counter()
        with torch.inference_mode(), self._inference_slots:
            self._model([dummy.to(self._device)])
        logger.info(
            "[DefectDetectionService] Warmup inference took %.0f ms",
            (time.perf_counter() - started) * 1000,
        )

    def detect_defect(self, image_bytes: bytes) -> dict:
        """
        Inspect an image and return the predicted defect class.

        Parameters
        ----------
        image_bytes : bytes
            Raw image bytes (JPEG, PNG, etc.)

        Returns
        -------
        dict
            ``defect_type`` (primary class or ``no_defect``), ``confidence``
            and the full ``detections`` list ordered by confidence.
        """
        import torch

        try:
            image = Image.open(io.BytesIO(image_bytes))
            width, height = image.size
        except Exception as exc:
            raise ValueError("Image could not be decoded") from exc

        # Pillow only errors above 2 * MAX_IMAGE_PIXELS (~358 MP) and merely
        # warns above ~89 MP, so a 50 MP upload would still decode fully.
        if width * height > self._max_pixels:
            raise ImageTooLargeError(
                f"Image is too large: {width}x{height} exceeds the "
                f"{self._max_pixels} pixel limit"
            )

        # Phone photos carry rotation in EXIF; normalise so boxes line up with
        # what a browser renders via naturalWidth / naturalHeight.
        try:
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as exc:
            raise ValueError("Image could not be decoded") from exc

        # Equivalent to torchvision's ToTensor(): HWC uint8 -> CHW float in [0, 1].
        image_tensor = (
            torch.from_numpy(np.array(image))
            .permute(2, 0, 1)
            .float()
            .div(255.0)
        )

        logger.info("[DefectDetectionService] Running pruned Faster R-CNN ...")
        with torch.inference_mode(), self._inference_slots:
            predictions = self._model([image_tensor.to(self._device)])

        prediction = predictions[0]
        boxes = prediction["boxes"].detach().cpu()
        labels = prediction["labels"].detach().cpu()
        scores = prediction["scores"].detach().cpu()

        detections: list[dict] = []
        for box, label, score in zip(boxes, labels, scores):
            confidence = float(score)
            if confidence < self._score_threshold:
                continue
            label_id = int(label)
            if label_id not in ID_TO_CLASS or label_id == 0:
                continue
            detections.append(
                {
                    "defect_type": ID_TO_CLASS[label_id],
                    "confidence": round(confidence, 4),
                    "box": [round(float(value), 2) for value in box.tolist()],
                }
            )

        detections.sort(key=lambda detection: detection["confidence"], reverse=True)

        if detections:
            primary = detections[0]
            return {
                "defect_type": primary["defect_type"],
                "confidence": primary["confidence"],
                "detection_threshold": self._score_threshold,
                "detections": detections,
            }

        return {
            "defect_type": NO_DEFECT_CLASS,
            "confidence": 0.0,
            "detection_threshold": self._score_threshold,
            "detections": [],
        }
