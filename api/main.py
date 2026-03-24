from fastapi import FastAPI
from api.get_transcript_from_audio import router as transcript_router
import os
from fastapi.staticfiles import StaticFiles

def create_app() -> FastAPI:
    """Application factory for FastAPI."""
    app = FastAPI(
        title="Audio Transcription Service",
        description="API for processing audio and returning transcripts using AI models.",
        version="1.0.0"
    )
    
    # Include grouped routers
    app.include_router(transcript_router, prefix="/api/v1")
    
    # Healthcheck / root endpoint
    @app.get("/api/v1/health", tags=["Health"])
    def read_root():
        return {"status": "healthy", "service": "Audio Transcription API"}
    
    # Mount the UI directory
    ui_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
    if os.path.exists(ui_dir):
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
        
    return app

app = create_app()
