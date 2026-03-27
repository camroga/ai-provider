"""
Service layer — Bill Recognition Service.

Pure business logic: no model loading here.
The Donut processor and model are injected at construction time from the ModelRegistry.
"""

import io
import logging
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)


class BillRecognitionService:
    """
    Service handling business logic for bill/invoice recognition using Donut.

    Parameters
    ----------
    ocr : paddleocr.PaddleOCR
        Pre-loaded PaddleOCR instance (injected by the DI layer).
    """

    # Default questions to extract key bill fields
    DEFAULT_QUESTIONS = [
        "What is the total amount?",
        "What is the date?",
        "What is the vendor name?",
        "What is the invoice number?",
        "What is the tax amount?",
    ]

    def __init__(self, ocr: Any) -> None:
        self._ocr = ocr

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
            Dictionary containing extracted fields and full text.
        """
        # PaddleOCR can take bytes or a PIL image.
        # However, it often prefers a path or a numpy array (cv2 style).
        # We'll use the PIL image and convert to numpy if needed.
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        import numpy as np
        img_array = np.array(image)

        # Run OCR
        # result is a list of [box, (text, score)]
        logger.info("[BillRecognitionService] Running PaddleOCR ...")
        ocr_result = self._ocr.ocr(img_array)
        
        # Flatten and extract text
        full_text = []
        if ocr_result and ocr_result[0]:
            for line in ocr_result[0]:
                full_text.append(line[1][0])
        
        text_blob = "\n".join(full_text)
        
        # Basic heuristic extraction
        entities = self._extract_entities(text_blob)
        
        return {"entities": entities, "full_text": text_blob}

    def _extract_entities(self, text: str) -> dict:
        """Simple heuristic extraction from OCR text."""
        import re
        
        results = {
            "Total Amount": "Not found",
            "Date": "Not found",
            "Vendor": "Not found"
        }
        
        # Try to find currency-like amounts
        amount_matches = re.findall(r"(\d+[\.,]\d{2})", text)
        if amount_matches:
            # Often the largest or last amount is the total
            results["Total Amount"] = amount_matches[-1]
            
        # Try to find dates (simple patterns)
        date_matches = re.findall(r"(\d{2}/\d{2}/\d{2,4}|\d{4}-\d{2}-\d{2})", text)
        if date_matches:
            results["Date"] = date_matches[0]
            
        # Vendor is usually the first line
        lines = text.split("\n")
        if lines:
            results["Vendor"] = lines[0]
            
        return results

