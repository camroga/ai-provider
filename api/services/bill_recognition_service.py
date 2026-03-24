import io
import re
import torch
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

# Global variable to hold the model and processor so they are loaded only once
_donut_processor = None
_donut_model = None

MODEL_NAME = "naver-clova-ix/donut-base-finetuned-docvqa"


def get_donut_pipeline():
    """Lazy-loads the Donut processor and model (singleton pattern)."""
    global _donut_processor, _donut_model

    if _donut_processor is None or _donut_model is None:
        # Device priority: CUDA (Linux/Windows) > MPS (Mac) > CPU
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        _donut_processor = DonutProcessor.from_pretrained(MODEL_NAME)

        _donut_model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
        _donut_model.to(device)
        _donut_model.eval()

    return _donut_processor, _donut_model


class BillRecognitionService:
    """Service handling business logic for bill/invoice recognition using Donut."""

    # Default questions to extract key bill fields
    DEFAULT_QUESTIONS = [
        "What is the total amount?",
        "What is the date?",
        "What is the vendor name?",
        "What is the invoice number?",
        "What is the tax amount?",
    ]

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
        processor, model = get_donut_pipeline()
        device = next(model.parameters()).device

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = {}
        for question in self.DEFAULT_QUESTIONS:
            answer = self._ask(image, question, processor, model, device)
            results[question] = answer

        return {"entities": results}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ask(
        self,
        image: Image.Image,
        question: str,
        processor,
        model,
        device,
    ) -> str:
        """Runs a single DocVQA question through the Donut model."""
        task_prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"

        decoder_input_ids = processor.tokenizer(
            task_prompt,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(device)

        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=128,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        sequence = processor.batch_decode(outputs.tolist())[0]
        sequence = sequence.replace(processor.tokenizer.eos_token, "")
        sequence = sequence.replace(processor.tokenizer.pad_token, "")
        # Extract only the answer portion
        match = re.search(r"<s_answer>(.*?)(?:</s_answer>|$)", sequence, re.DOTALL)
        return match.group(1).strip() if match else sequence.strip()
