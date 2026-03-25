"""
Presentation layer — Audio Transcript router.

Dependency injection wires the pre-loaded Whisper pipeline from ModelRegistry
into TranscriptService. No model loading happens here.
"""

import logging
from typing import Protocol

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from .infrastructure.model_registry import model_registry
from .services.transcript_service import TranscriptService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain / Core interfaces
# ---------------------------------------------------------------------------

class IAudioTranscriptService(Protocol):
    """Contract for audio transcription services."""

    def get_transcript(self, audio_bytes: bytes) -> str:
        ...


# ---------------------------------------------------------------------------
# Infrastructure / Dependency Injection
# ---------------------------------------------------------------------------

def get_ai_service() -> IAudioTranscriptService:
    """Provide a TranscriptService backed by the lazy-loaded Whisper pipeline."""
    whisper_pipeline = model_registry.get_whisper_pipeline()
    return TranscriptService(whisper_pipeline=whisper_pipeline)


# ---------------------------------------------------------------------------
# Presentation / Controllers
# ---------------------------------------------------------------------------

class AudioTranscriptAPI:
    """API Controller grouping all transcript-related endpoints."""

    def __init__(self) -> None:
        self.router = APIRouter(tags=["Audio Transcription"])
        self._setup_routes()

    def _setup_routes(self) -> None:
        self.router.add_api_route(
            "/transcript",
            self.upload_audio_for_transcript,
            methods=["POST"],
            summary="Upload audio to receive transcript text",
        )

    async def upload_audio_for_transcript(
        self,
        audio: UploadFile = File(...),
        service: IAudioTranscriptService = Depends(get_ai_service),
    ) -> dict:
        logger.info(f"Received audio transcription request for file: {audio.filename}")
        if not audio.filename:
            logger.warning("Transcription request rejected: Filename missing")
            raise HTTPException(status_code=400, detail="Filename missing")

        if not audio.filename.lower().endswith((".mp3", ".wav")):
            logger.warning(f"Transcription request rejected: Unsupported file extension for {audio.filename}")
            raise HTTPException(
                status_code=400, detail="Only .mp3 and .wav files are supported"
            )

        logger.debug(f"Reading audio bytes for {audio.filename}")
        audio_read = await audio.read()
        if not isinstance(audio_read, bytes):
            raise HTTPException(status_code=500, detail="Expected bytes from audio read")
        audio_bytes: bytes = audio_read

        try:
            logger.debug(f"Passing {len(audio_bytes)} bytes to transcript service")
            transcript_text = service.get_transcript(audio_bytes)
            logger.info(f"Successfully transcribed audio file: {audio.filename}")
        except Exception as e:
            logger.error(f"Error during audio transcription: {e}", exc_info=True)
            raise HTTPException(
                status_code=500, detail="Internal server error during transcription."
            )

        return {"filename": audio.filename, "transcript": transcript_text}


# Expose the configured router
api_controller = AudioTranscriptAPI()
router = api_controller.router
