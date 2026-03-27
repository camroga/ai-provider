"""
Service layer — Transcript Service.

Pure business logic: no model loading here.
The Vosk model is injected at construction time from the ModelRegistry.
"""

import json
import logging
from typing import Any

import ffmpeg
from vosk import KaldiRecognizer

logger = logging.getLogger(__name__)


class TranscriptService:
    """
    Service handling business logic for audio transcription using Vosk.

    Parameters
    ----------
    vosk_model : vosk.Model
        Pre-loaded Vosk model (injected by the DI layer).
    """

    def __init__(self, vosk_model: Any) -> None:
        self._model = vosk_model

    def get_transcript(self, audio_bytes: bytes) -> str:
        """
        Processes audio data and returns the transcript using Vosk.
        Uses ffmpeg to normalize audio to 16kHz mono PCM via pipes (no temp files).
        """
        logger.info(f"Generating transcript for {len(audio_bytes)} bytes of audio")
        
        try:
            # Use ffmpeg to convert to 16kHz mono s16le PCM via stdin pipe
            process = (
                ffmpeg
                .input("pipe:")
                .output("pipe:", format="s16le", acodec="pcm_s16le", ac=1, ar=16000)
                .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True, quiet=True)
            )
            
            # Pipe the audio bytes and get the PCM output
            pcm_data, _ = process.communicate(input=audio_bytes)
            
            rec = KaldiRecognizer(self._model, 16000)
            rec.AcceptWaveform(pcm_data)
            
            result = json.loads(rec.FinalResult())
            transcript_text = result.get("text", "").strip()
            
            logger.info(f"Transcription complete: {len(transcript_text)} characters")
            return transcript_text

        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise
