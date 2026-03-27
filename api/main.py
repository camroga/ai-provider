import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from api.get_bill_information_from_image import router as bill_router
from api.get_transcript_from_audio import router as transcript_router
from api.infrastructure.model_registry import model_registry
from api.services.bill_recognition_service import BillRecognitionService
from api.services.transcript_service import TranscriptService

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Project root for static files and model paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = os.path.join(ROOT_DIR, "models")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and services on startup."""
    logger.info("Initializing services...")
    
    # Initialize services with lazy-loaded models
    app.state.transcript_service = TranscriptService(
        vosk_model=model_registry.get_vosk_model()
    )
    app.state.bill_recognition_service = BillRecognitionService(
        ocr=model_registry.get_paddle_ocr()
    )
    yield


def create_app() -> FastAPI:
    """Application factory."""
    app = FastAPI(
        title="AI Provider Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Middleware: Request logging
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        response = await call_next(request)
        logger.info(f"{request.method} {request.url.path} -> {response.status_code}")
        return response

    # Routers
    app.include_router(transcript_router, prefix="/api/v1")
    app.include_router(bill_router, prefix="/api/v1")

    # Health check
    @app.get("/api/v1/health", tags=["Health"])
    def health():
        return {"status": "healthy", "service": "AI Provider API"}

    # Static UI
    ui_dir = os.path.join(ROOT_DIR, "ui")
    if os.path.exists(ui_dir):
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app


app = create_app()