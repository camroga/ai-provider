"""
Presentation layer — Defect Detection router.
"""

import asyncio
import logging
import math
import os
import time
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from api.services.defect_detection_service import ImageTooLargeError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")

# Hard cap on the request body read from the multipart upload.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Admission control for the CPU-bound forward pass. 5 s of waiting is roughly
# depth 7 at ~0.66 s per CPU inference (measured on this model) — far beyond
# what the single-user dashboard needs, so a 503 here means something is wrong
# rather than merely busy.
DEFAULT_INFERENCE_MAX_WAIT_SECONDS = 5.0
INFERENCE_MAX_WAIT_SECONDS_ENV = "DEFECT_INFERENCE_MAX_WAIT_SECONDS"
GATE_STATE_ATTR = "defect_inference_gate"


class InferenceGate:
    """Event-loop-side admission control for the CPU-bound defect detector.

    ``DefectDetectionService`` already bounds simultaneous forward passes with
    a threading semaphore, but that semaphore is acquired *inside* the worker
    thread — by then the request already holds an anyio threadpool token. A
    burst larger than the threadpool limiter (40 tokens by default) therefore
    starves ``/api/v1/health`` and the other sync endpoints while the detector
    simply queues. This gate is acquired on the event loop *before* offloading,
    with a bounded wait, so a waiting request holds no worker token and
    fast-fails with 503 instead of piling up.

    Build one per app in ``create_app()`` — never as a module global: an
    ``asyncio.Semaphore`` that has ever blocked is bound to the loop it blocked
    on, and tests build several apps on several loops.
    """

    def __init__(
        self,
        max_concurrency: int = 1,
        max_wait_seconds: float = DEFAULT_INFERENCE_MAX_WAIT_SECONDS,
    ) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_wait_seconds = max_wait_seconds
        self.accepted = 0
        self.rejected = 0
        self.in_flight = 0
        self._slots = asyncio.Semaphore(self.max_concurrency)

    @classmethod
    def from_env(cls) -> "InferenceGate":
        """Build a gate with the wait budget read from the environment."""
        raw = os.getenv(INFERENCE_MAX_WAIT_SECONDS_ENV)
        if raw is None or not raw.strip():
            return cls(max_wait_seconds=DEFAULT_INFERENCE_MAX_WAIT_SECONDS)
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        # ``float()`` accepts "nan", "inf" and "1e999"; a non-finite wait turns
        # asyncio.wait_for() into an unbounded wait, which is the pile-up this
        # gate exists to prevent.
        if not math.isfinite(value) or value <= 0:
            logger.warning(
                "Ignoring invalid %s=%r; using %.1f seconds",
                INFERENCE_MAX_WAIT_SECONDS_ENV,
                raw,
                DEFAULT_INFERENCE_MAX_WAIT_SECONDS,
            )
            return cls(max_wait_seconds=DEFAULT_INFERENCE_MAX_WAIT_SECONDS)
        return cls(max_wait_seconds=value)

    async def acquire(self) -> float | None:
        """Wait at most ``max_wait_seconds`` for a slot.

        Returns the wait in seconds, or ``None`` when the wait timed out.
        """
        started = time.perf_counter()
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=self.max_wait_seconds)
        except asyncio.TimeoutError:
            self.rejected += 1
            return None
        self.accepted += 1
        self.in_flight += 1
        return time.perf_counter() - started

    def release(self) -> None:
        self.in_flight -= 1
        self._slots.release()


# ---------------------------------------------------------------------------
# Domain / Core interfaces
# ---------------------------------------------------------------------------

class IDefectDetectionService(Protocol):
    """Contract for surface defect detection services."""

    def detect_defect(self, image_bytes: bytes) -> dict:
        """Processes an image and returns the predicted defect class."""
        ...


# ---------------------------------------------------------------------------
# Infrastructure / Dependency Injection
# ---------------------------------------------------------------------------

def get_defect_service(request: Request) -> IDefectDetectionService:
    """Provide a DefectDetectionService from the app state."""
    service = getattr(request.app.state, "defect_detection_service", None)
    if not service:
        raise HTTPException(status_code=503, detail="Defect detection service not available")
    return service


# ---------------------------------------------------------------------------
# Router Definition
# ---------------------------------------------------------------------------

router = APIRouter(tags=["Defect Detection"])


@router.post(
    "/defect-detection",
    summary="Upload a surface image to receive the detected defect class",
    response_description="Defect class and bounding boxes detected in the image",
)
async def upload_image_for_defect_detection(
    request: Request,
    image: Annotated[UploadFile, File(description="Surface image file to inspect")],
    service: Annotated[IDefectDetectionService, Depends(get_defect_service)],
) -> dict:
    """
    Endpoint to inspect an uploaded surface image and return:
    - defect_type: primary defect class (crazing, inclusion, patches,
      pitted_surface, rolled-in_scale, scratches) or no_defect
    - confidence: score of the primary detection
    - detections: all detections above the confidence threshold
    """
    if not image.filename:
        raise HTTPException(status_code=400, detail="Filename missing")

    if not image.filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    started = time.perf_counter()
    try:
        # NOTE: by the time this handler runs, FastAPI has already resolved
        # File(...) via request.form(), so Starlette has parsed and spooled the
        # multipart upload to disk — this read cap is only a second line of
        # defense. The real pre-parse guard is RequestBodyLimitMiddleware in
        # api/main.py (MAX_REQUEST_BODY_BYTES, default 11 MB, covers every
        # route including bill/transcript). Keep reading at most
        # MAX_UPLOAD_BYTES + 1 so this route still enforces its tighter 10 MB
        # file limit when a body fits under the app-wide cap.
        image_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
            )

        # Inference is CPU-bound and synchronous: run it off the event loop so
        # /health and the other endpoints stay responsive. Take the admission
        # slot here, on the loop, so a request queued behind a slow forward
        # pass holds no anyio worker token (see InferenceGate). Skipped when the
        # app has no gate (bare routers built in tests); the service's threading
        # semaphore remains the hard bound either way.
        gate: InferenceGate | None = getattr(request.app.state, GATE_STATE_ATTR, None)
        queue_wait = 0.0
        if gate is not None:
            waited = await gate.acquire()
            if waited is None:
                logger.warning(
                    "defect-detection busy: no inference slot within %.2fs "
                    "(in_flight=%d rejected=%d)",
                    gate.max_wait_seconds,
                    gate.in_flight,
                    gate.rejected,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Defect detector is busy; retry shortly",
                    headers={"Retry-After": "1"},
                )
            queue_wait = waited
        try:
            detection = await run_in_threadpool(service.detect_defect, image_bytes)
        finally:
            if gate is not None:
                gate.release()
        logger.info(
            "defect-detection filename=%s defect_type=%s confidence=%s "
            "threshold=%s queue_wait_ms=%.0f latency_ms=%.0f",
            image.filename,
            detection.get("defect_type"),
            detection.get("confidence"),
            detection.get("detection_threshold"),
            queue_wait * 1000,
            (time.perf_counter() - started) * 1000,
        )
        return {"filename": image.filename, "defect_detection": detection}
    except ImageTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during defect detection for {image.filename}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal error during defect detection process."
        )
