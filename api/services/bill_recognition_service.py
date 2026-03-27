"""
Service layer — Bill Recognition Service.

Pure business logic: no model loading here.
The OCR model is injected at construction time from the ModelRegistry.
"""

import io
import logging
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)


class BillRecognitionService:
    """
    Service handling business logic for bill/invoice recognition using PaddleOCR.

    Parameters
    ----------
    ocr : Any
        Pre-loaded OCR instance (injected by the DI layer).
    """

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
        # We'll use the PIL image directly.
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # result is a list of (bbox, text, confidence)
        logger.info("[BillRecognitionService] Running deepghs/paddleocr ...")
        ocr_result = self._ocr(image)
        
        # Flatten and extract text
        full_text = []
        for bbox, text, confidence in ocr_result:
            full_text.append(text)
        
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
        
        # 1. Total Amount: Number after the text 'Total'
        # Matches patterns like 'Total 123.45', 'Total Amount: 123.45', 'TOTAL: 123.45'
        # Skip intermediate words (e.g., 'Amount', 'Net') using .*? up to the first amount pattern.
        total_match = re.search(r"Total.*?(\d+[\.,]\d{2})", text, re.IGNORECASE | re.DOTALL)
        if total_match:
            results["Total Amount"] = total_match.group(1)
            
        # 2. Date (kept from previous implementation)
        date_matches = re.findall(r"(\d{2}/\d{2}/\d{2,4}|\d{4}-\d{2}-\d{2})", text)
        if date_matches:
            results["Date"] = date_matches[0]
            
        # 3. Vendor: Info after 'NIF:' or 'NIT:'
        # Matches patterns like 'NIF: 12345678A', 'NIF-B12345678', 'nif 98765432-Z', 'NIT:9009432434'
        vendor_match = re.search(r"(?:NIF|NIT)\s*[:\-]?\s*(\S+)", text, re.IGNORECASE)
        if vendor_match:
            results["Vendor"] = vendor_match.group(1)
            
        return results

