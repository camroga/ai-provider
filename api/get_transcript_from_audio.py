"""
Presentation layer — Audio Transcript router.
"""

import logging
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain / Core interfaces
# ---------------------------------------------------------------------------

class IAudioTranscriptService(Protocol):
    """Contract for audio transcription services."""

    def get_transcript(self, audio_bytes: bytes) -> str:
        """Processes audio bytes and returns a transcript string."""
        ...


# ---------------------------------------------------------------------------
# Infrastructure / Dependency Injection
# ---------------------------------------------------------------------------

def get_transcript_service(request: Request) -> IAudioTranscriptService:
    """Provide a TranscriptService from the app state."""
    service = getattr(request.app.state, "transcript_service", None)
    if not service:
        raise HTTPException(status_code=503, detail="Transcript service not available")
    return service


# ---------------------------------------------------------------------------
# Router Definition
# ---------------------------------------------------------------------------

router = APIRouter(tags=["Audio Transcription"])


@router.post(
    "/transcript",
    summary="Upload audio to receive transcript text",
    response_description="The transcribed text from the audio file",
)
async def upload_audio_for_transcript(
    audio: Annotated[UploadFile, File(description="Audio file (only .wav supported)")],
    service: Annotated[IAudioTranscriptService, Depends(get_transcript_service)],
) -> dict:
    """
    Endpoint to process an uploaded audio file and return its transcription.
    Currently, only WAV files are supported.
    """
    logger.info(f"Received transcription request for {audio.filename}")

    if not audio.filename:
        raise HTTPException(status_code=400, detail="Filename missing")

    if not audio.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Only .wav files are supported.",
        )

    try:
        audio_bytes = await audio.read()
        transcript_text = service.get_transcript(audio_bytes)
        return {"filename": audio.filename, "transcript": transcript_text}
    except Exception as e:
        logger.error(f"Error during transcription for {audio.filename}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal error during transcription process."
        )
