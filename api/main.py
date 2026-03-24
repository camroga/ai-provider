from fastapi import FastAPI, Request
from api.get_transcript_from_audio import router as transcript_router
from api.get_bill_information_from_image import router as bill_router
import os
import logging
from fastapi.staticfiles import StaticFiles
import uvicorn

logger = logging.getLogger(__name__)

def create_app() -> FastAPI:
    """Application factory for FastAPI."""
    app = FastAPI(
        title="AI Provider Service",
        description="API for processing audio transcription and bill/invoice recognition using AI models.",
        version="1.0.0"
    )
    
    @app.middleware("http")
    async def log_502_errors(request: Request, call_next):
        response = await call_next(request)
        if response.status_code == 502:
            logger.error(f"Server returned 502 error - Method: {request.method} Path: {request.url.path}")
        return response
    
    # Include grouped routers
    app.include_router(transcript_router, prefix="/api/v1")
    app.include_router(bill_router, prefix="/api/v1")
    
    # Healthcheck / root endpoint
    @app.get("/api/v1/health", tags=["Health"])
    def read_root():
        return {"status": "healthy", "service": "AI Provider API"}
    
    # Mount the UI directory
    ui_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
    if os.path.exists(ui_dir):
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
        
    return app

app = create_app()