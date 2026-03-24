import tempfile
import os
import torch
from transformers import pipeline

# Global variable to hold the model pipeline so it's loaded only once
_whisper_pipeline = None

def get_whisper_pipeline():
    global _whisper_pipeline
    if _whisper_pipeline is None:
        # Device priority: CUDA (Linux/Windows) > MPS (Mac) > CPU
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        _whisper_pipeline = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3",
            device=device,
            torch_dtype=torch.float16 if device in ("cuda", "mps") else torch.float32,
        )
    return _whisper_pipeline


class TranscriptService:
    """Service handling business logic for audio transcription."""

    def get_transcript(self, audio_bytes: bytes) -> str:
        """
        Processes audio data and returns the transcript using openai/whisper-large-v3.
        """
        pipe = get_whisper_pipeline()
        
        # Write bytes to a temporary mp3 file so ffmpeg can decode it
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_audio_path = temp_audio.name
            
        try:
            # Generate the transcription
            result = pipe(temp_audio_path)
            transcript_text = result.get("text", "")
        finally:
            # Clean up the temporary file
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
                
        return transcript_text.strip()
