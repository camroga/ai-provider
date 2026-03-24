from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from typing import Protocol
from .services.bill_recognition_service import BillRecognitionService

SUPPORTED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff"}
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif")


# --- Domain / Core Interfaces ---
class IBillRecognitionService(Protocol):
    """Protocol defining the contract for bill/invoice recognition services."""

    def get_bill_information(self, image_bytes: bytes) -> dict:
        ...


# --- Infrastructure / Dependency Injection ---
def get_ai_service() -> IBillRecognitionService:
    """Provides the bill recognition service."""
    return BillRecognitionService()


# --- Presentation / Controllers ---
class BillRecognitionAPI:
    """API Controller class grouping all bill-recognition-related endpoints."""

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
                detail=f"Unsupported file type. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}",
            )

        # 1. Read input data
        image_bytes = await image.read()

        # 2. Delegate to the injected domain service
        bill_info = service.get_bill_information(image_bytes)

        # 3. Return the response
        return {
            "filename": image.filename,
            "bill_information": bill_info,
        }


# Expose the configured router
api_controller = BillRecognitionAPI()
router = api_controller.router
