"""
Presentation layer — Bill Recognition router.

Dependency injection wires the pre-loaded Donut processor and model from
ModelRegistry into BillRecognitionService. No model loading happens here.
"""

import logging
from typing import Protocol

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from .infrastructure.model_registry import model_registry
from .services.bill_recognition_service import BillRecognitionService

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif")


# ---------------------------------------------------------------------------
# Domain / Core interfaces
# ---------------------------------------------------------------------------

class IBillRecognitionService(Protocol):
    """Contract for bill/invoice recognition services."""

    def get_bill_information(self, image_bytes: bytes) -> dict:
        ...


# ---------------------------------------------------------------------------
# Infrastructure / Dependency Injection
# ---------------------------------------------------------------------------

def get_ai_service() -> IBillRecognitionService:
    """Provide a BillRecognitionService backed by the lazy-loaded Donut model."""
    processor, model = model_registry.get_donut_model()
    return BillRecognitionService(
        processor=processor,
        model=model,
    )


# ---------------------------------------------------------------------------
# Presentation / Controllers
# ---------------------------------------------------------------------------

class BillRecognitionAPI:
    """API Controller grouping all bill-recognition-related endpoints."""

    def __init__(self) -> None:
        self.router = APIRouter(tags=["Bill Recognition"])
        self._setup_routes()

    def _setup_routes(self) -> None:
        self.router.add_api_route(
            "/bill",
            self.upload_image_for_bill_information,
            methods=["POST"],
            summary="Upload a bill/invoice image to receive structured information",
        )

    async def upload_image_for_bill_information(
        self,
        image: UploadFile = File(...),
        service: IBillRecognitionService = Depends(get_ai_service),
    ) -> dict:
        if not image.filename:
            raise HTTPException(status_code=400, detail="Filename missing")

        if not image.filename.lower().endswith(SUPPORTED_EXTENSIONS):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
            )

        image_bytes = await image.read()

        try:
            bill_info = service.get_bill_information(image_bytes)
        except Exception as e:
            logger.error(f"Error during bill recognition: {e}", exc_info=True)
            raise HTTPException(
                status_code=500, detail="Internal server error during bill recognition."
            )

        return {"filename": image.filename, "bill_information": bill_info}


# Expose the configured router
api_controller = BillRecognitionAPI()
router = api_controller.router
