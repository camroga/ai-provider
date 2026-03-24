"""
Service layer — Transcript Service.

Pure business logic: no model loading here.
The Whisper pipeline is injected at construction time from the ModelRegistry.
"""

import logging
import os
import tempfile
from typing import Any

logger = logging.getLogger(__name__)


class TranscriptService:
    """
    Service handling business logic for audio transcription.

    Parameters
    ----------
    whisper_pipeline : transformers.Pipeline
        Pre-loaded Whisper ASR pipeline (injected by the DI layer).
    """

    def __init__(self, whisper_pipeline: Any) -> None:
        self._pipeline = whisper_pipeline

    def get_transcript(self, audio_bytes: bytes) -> str:
        """
        Processes audio data and returns the transcript.

        Parameters
        ----------
        audio_bytes : bytes
            Raw audio bytes (mp3).

        Returns
        -------
        str
            Transcribed text.
        """
        # Write bytes to a temporary mp3 file so ffmpeg can decode it
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            result = self._pipeline(tmp_path)
            transcript_text = result.get("text", "")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return transcript_text.strip()
