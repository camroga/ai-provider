import logging
import os

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from api.get_bill_information_from_image import router as bill_router
from api.get_transcript_from_audio import router as transcript_router
from api.infrastructure.model_registry import model_registry
from api.services.transcript_service import TranscriptService
from api.services.bill_recognition_service import BillRecognitionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load whisper pipeline when the server is turning on
    logger.info("Loading models on startup...")
    whisper_pipeline = model_registry.get_whisper_pipeline()
    app.state.transcript_service = TranscriptService(whisper_pipeline=whisper_pipeline)
    
    # Initialize bill recognition as well
    # processor, model = model_registry.get_donut_model()
    # app.state.bill_recognition_service = BillRecognitionService(processor=processor, model=model)
    yield

def create_app() -> FastAPI:
    """Application factory for FastAPI."""
    app = FastAPI(
        title="AI Provider Service",
        description="API for processing audio transcription and bill/invoice recognition using AI models.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Middleware
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def log_errors(request: Request, call_next):
        try:
            response = await call_next(request)
            logger.info(f"{request.method} {request.url.path} -> {response.status_code}")
            return response
        except Exception as e:
            logger.exception(f"Unhandled error on {request.method} {request.url.path}: {e}")
            raise

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(transcript_router, prefix="/api/v1")
    app.include_router(bill_router, prefix="/api/v1")

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/api/v1/health", tags=["Health"])
    def read_root():
        return {"status": "healthy", "service": "AI Provider API"}

    # ------------------------------------------------------------------
    # Static UI
    # ------------------------------------------------------------------
    ui_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
    logger.info(f"UI directory: {ui_dir}")
    logger.info(f"UI exists: {os.path.exists(ui_dir)}")
    if os.path.exists(ui_dir):
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app


app = create_app()