import pytest
from api.services.bill_recognition_service import BillRecognitionService

def test_extract_entities_nif():
    service = BillRecognitionService(ocr=None)
    text = "Some text before\nNIF: 12345678A\nSome text after"
    entities = service._extract_entities(text)
    assert entities["Vendor"] == "12345678A"

def test_extract_entities_nif_alt():
    service = BillRecognitionService(ocr=None)
    text = "Invoice details\nNIF-B12345678\nTotal: 100.00"
    entities = service._extract_entities(text)
    assert entities["Vendor"] == "B12345678"

def test_extract_entities_nit():
    service = BillRecognitionService(ocr=None)
    text = "Vendor Info\nNIT:9009432434\nDate: 2023-01-01"
    entities = service._extract_entities(text)
    assert entities["Vendor"] == "9009432434"

def test_extract_entities_lowercase():
    service = BillRecognitionService(ocr=None)
    text = "nif 98765432-Z"
    entities = service._extract_entities(text)
    assert entities["Vendor"] == "98765432-Z"

def test_extract_entities_total_amount():
    service = BillRecognitionService(ocr=None)
    text = "TOTAL: 123.45"
    entities = service._extract_entities(text)
    assert entities["Total Amount"] == "123.45"

def test_extract_entities_date():
    service = BillRecognitionService(ocr=None)
    text = "Date: 27/03/2026"
    entities = service._extract_entities(text)
    assert entities["Date"] == "27/03/2026"
