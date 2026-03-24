"""
Service layer — Bill Recognition Service.

Pure business logic: no model loading here.
The Donut processor and model are injected at construction time from the ModelRegistry.
"""

import io
import logging
import re
from typing import Any

import torch
from PIL import Image

logger = logging.getLogger(__name__)


class BillRecognitionService:
    """
    Service handling business logic for bill/invoice recognition using Donut.

    Parameters
    ----------
    processor : transformers.DonutProcessor
        Pre-loaded Donut processor (injected by the DI layer).
    model : transformers.VisionEncoderDecoderModel
        Pre-loaded Donut model already moved to the target device (injected).
    """

    # Default questions to extract key bill fields
    DEFAULT_QUESTIONS = [
        "What is the total amount?",
        "What is the date?",
        "What is the vendor name?",
        "What is the invoice number?",
        "What is the tax amount?",
    ]

    def __init__(self, processor: Any, model: Any) -> None:
        self._processor = processor
        self._model = model
        self._device = next(model.parameters()).device

    def get_bill_information(self, image_bytes: bytes) -> dict:
        """
        Processes an image of a bill/invoice and returns structured information.

        Parameters
        ----------
        image_bytes : bytes
            Raw image bytes (JPEG, PNG, etc.)

        Returns
        -------
        dict
            Dictionary containing answers to common bill-related questions.
        """
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = {}
        for question in self.DEFAULT_QUESTIONS:
            results[question] = self._ask(image, question)

        return {"entities": results}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ask(self, image: Image.Image, question: str) -> str:
        """Runs a single DocVQA question through the Donut model."""
        task_prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"

        decoder_input_ids = self._processor.tokenizer(
            task_prompt,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(self._device)

        pixel_values = (
            self._processor(image, return_tensors="pt").pixel_values.to(self._device)
        )

        with torch.no_grad():
            outputs = self._model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=128,
                pad_token_id=self._processor.tokenizer.pad_token_id,
                eos_token_id=self._processor.tokenizer.eos_token_id,
            )

        sequence = self._processor.batch_decode(outputs.tolist())[0]
        sequence = sequence.replace(self._processor.tokenizer.eos_token, "")
        sequence = sequence.replace(self._processor.tokenizer.pad_token, "")

        match = re.search(r"<s_answer>(.*?)(?:</s_answer>|$)", sequence, re.DOTALL)
        return match.group(1).strip() if match else sequence.strip()
