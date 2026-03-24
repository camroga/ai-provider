import logging
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from typing import Protocol
from .services.transcript_service import TranscriptService

logger = logging.getLogger(__name__)

# --- Domain / Core Interfaces ---
class IAudioTranscriptService(Protocol):
    """Protocol defining the contract for audio transcription services."""
    def get_transcript(self, audio_bytes: bytes) -> str:
        ...

# --- Infrastructure / Dependency Injection ---
def get_ai_service() -> IAudioTranscriptService:
    """Provides the transcript service."""
    return TranscriptService()

# --- Presentation / Controllers ---
class AudioTranscriptAPI:
    """API Controller class grouping all transcript-related endpoints."""
    def __init__(self) -> None:
        self.router = APIRouter(tags=["Audio Transcription"])
        self._setup_routes()

    def _setup_routes(self) -> None:
        self.router.add_api_route(
            "/transcript", 
            self.upload_audio_for_transcript, 
            methods=["POST"], 
            summary="Upload audio to receive transcript text"
        )

    async def upload_audio_for_transcript(
        self, 
        audio: UploadFile = File(...), 
        service: IAudioTranscriptService = Depends(get_ai_service)
    ) -> dict:
        if not audio.filename:
            raise HTTPException(status_code=400, detail="Filename missing")
            
        if not audio.filename.endswith(".mp3"):
            raise HTTPException(status_code=400, detail="Only .mp3 files are supported")
            
        # 1. Read input data
        audio_bytes = await audio.read()
        
        # 2. Delegate to the injected domain service
        try:
            transcript_text = service.get_transcript(audio_bytes)
        except Exception as e:
            logger.error(f"Error during audio transcription: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error during transcription.")
        
        # 3. Return the response
        return {
            "filename": audio.filename,
            "transcript": transcript_text
        }

# Expose the configured router
api_controller = AudioTranscriptAPI()
router = api_controller.router
