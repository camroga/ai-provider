"""
Service layer — Transcript Service.

Pure business logic: no model loading here.
The Vosk model is injected at construction time from the ModelRegistry.
"""

import json
import logging
import os
import tempfile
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
        Uses ffmpeg to normalize audio to 16kHz mono PCM.

        Parameters
        ----------
        audio_bytes : bytes
            Raw audio bytes (wav).

        Returns
        -------
        str
            Transcribed text.
        """
        logger.info(f"Starting transcript generation for {len(audio_bytes)} bytes of audio data")
        
        # Write bytes to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            logger.info("Normalizing audio and running Vosk transcription")
            
            # Use ffmpeg to convert to 16kHz mono s16le PCM
            process = (
                ffmpeg
                .input(tmp_path)
                .output("pipe:", format="s16le", acodec="pcm_s16le", ac=1, ar=16000)
                .run_async(pipe_stdout=True, pipe_stderr=True, quiet=True)
            )

            rec = KaldiRecognizer(self._model, 16000)
            
            while True:
                data = process.stdout.read(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    pass

            result_json = rec.FinalResult()
            result = json.loads(result_json)
            transcript_text = result.get("text", "")
            
            logger.info(f"Transcription successful, generated {len(transcript_text)} characters")
        except Exception as e:
            logger.error(f"Error during Vosk transcription: {e}", exc_info=True)
            raise
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return transcript_text.strip()
