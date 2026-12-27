import io

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import api.get_defect_detection_image as defect_router_module
from api.get_defect_detection_image import router
from api.services.defect_detection_service import ImageTooLargeError


class FakeDefectService:
    def __init__(self, result=None, exc=None):
        self._result = result or {
            "defect_type": "scratches",
            "confidence": 0.91,
            "detections": [],
        }
        self._exc = exc

    def detect_defect(self, image_bytes: bytes) -> dict:
        if self._exc is not None:
            raise self._exc
        return self._result


def _make_client(service) -> TestClient:
    app = FastAPI()
    if service is not None:
        app.state.defect_detection_service = service
    app.include_router(router, prefix="/api/v1")
    return TestClient(app)


def _image_file(filename="surface.jpg"):
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), color=(128, 128, 128)).save(buffer, format="JPEG")
    buffer.seek(0)
    return {"image": (filename, buffer, "image/jpeg")}


def test_returns_detected_defect_class():
    client = _make_client(FakeDefectService())

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "surface.jpg"
    assert body["defect_detection"]["defect_type"] == "scratches"


def test_rejects_unsupported_extension():
    client = _make_client(FakeDefectService())

    response = client.post(
        "/api/v1/defect-detection",
        files={"image": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )

    assert response.status_code == 400


def test_returns_400_for_undecodable_image():
    client = _make_client(FakeDefectService(exc=ValueError("Image could not be decoded")))

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 400


def test_returns_500_on_unexpected_error():
    client = _make_client(FakeDefectService(exc=RuntimeError("boom")))

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 500


def test_returns_503_when_service_unavailable():
    client = _make_client(None)

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 503


def test_returns_413_when_upload_exceeds_byte_limit(monkeypatch):
    monkeypatch.setattr(defect_router_module, "MAX_UPLOAD_BYTES", 100)
    client = _make_client(FakeDefectService())

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 413


def test_returns_413_when_image_exceeds_pixel_limit():
    client = _make_client(
        FakeDefectService(exc=ImageTooLargeError("Image is too large"))
    )

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.status_code == 413


def test_exposes_applied_detection_threshold():
    result = {
        "defect_type": "patches",
        "confidence": 0.99,
        "detection_threshold": 0.7,
        "detections": [],
    }
    client = _make_client(FakeDefectService(result=result))

    response = client.post("/api/v1/defect-detection", files=_image_file())

    assert response.json()["defect_detection"]["detection_threshold"] == 0.7
