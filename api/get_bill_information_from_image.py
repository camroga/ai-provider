"""
Presentation layer — Bill Recognition router.
"""

import logging
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif")


# ---------------------------------------------------------------------------
# Domain / Core interfaces
# ---------------------------------------------------------------------------

class IBillRecognitionService(Protocol):
    """Contract for bill/invoice recognition services."""

    def get_bill_information(self, image_bytes: bytes) -> dict:
        """Processes an image and returns structured information."""
        ...


# ---------------------------------------------------------------------------
# Infrastructure / Dependency Injection
# ---------------------------------------------------------------------------

def get_bill_service(request: Request) -> IBillRecognitionService:
    """Provide a BillRecognitionService from the app state."""
    service = getattr(request.app.state, "bill_recognition_service", None)
    if not service:
        raise HTTPException(status_code=503, detail="Bill recognition service not available")
    return service


# ---------------------------------------------------------------------------
# Router Definition
# ---------------------------------------------------------------------------

router = APIRouter(tags=["Bill Recognition"])


@router.post(
    "/bill",
    summary="Upload a bill/invoice image to receive structured information",
    response_description="Structured information extracted from the bill image",
)
async def upload_image_for_bill_information(
    image: Annotated[UploadFile, File(description="Bill/invoice image file")],
    service: Annotated[IBillRecognitionService, Depends(get_bill_service)],
) -> dict:
    """
    Endpoint to process an uploaded bill image and extract relevant information such as:
    - Total Amount
    - Date
    - Vendor (NIF)
    - Full text transcript
    """
    if not image.filename:
        raise HTTPException(status_code=400, detail="Filename missing")

    filename_lower = image.filename.lower()
    if not filename_lower.endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    try:
        image_bytes = await image.read()
        bill_info = service.get_bill_information(image_bytes)
        return {"filename": image.filename, "bill_information": bill_info}
    except Exception as e:
        logger.error(f"Error during bill recognition for {image.filename}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal error during bill recognition process."
        )
