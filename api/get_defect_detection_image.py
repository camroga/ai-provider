"""
Presentation layer — Defect Detection router.
"""

import logging
import time
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from api.services.defect_detection_service import ImageTooLargeError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")

# Hard cap on the request body read from the multipart upload.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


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
        # /health and the other endpoints stay responsive.
        detection = await run_in_threadpool(service.detect_defect, image_bytes)
        logger.info(
            "defect-detection filename=%s defect_type=%s confidence=%s "
            "threshold=%s latency_ms=%.0f",
            image.filename,
            detection.get("defect_type"),
            detection.get("confidence"),
            detection.get("detection_threshold"),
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
