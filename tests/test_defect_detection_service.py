import io

import pytest
import torch
from PIL import Image

from api.services.defect_detection_service import (
    DefectDetectionService,
    ImageTooLargeError,
)


class FakeDetector:
    """Minimal stand-in for the Faster R-CNN model."""

    def __init__(self, predictions):
        self._predictions = predictions
        self.eval_called = False
        self.input_shapes = []

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, images):
        self.input_shapes.append(tuple(images[0].shape))
        return self._predictions


def _image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), color=(128, 128, 128)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _prediction(boxes, labels, scores):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "scores": torch.tensor(scores, dtype=torch.float32),
    }


def test_returns_highest_confidence_defect_class():
    detector = FakeDetector(
        [
            _prediction(
                boxes=[[10, 10, 50, 50], [20, 20, 80, 80]],
                labels=[3, 6],
                scores=[0.72, 0.91],
            )
        ]
    )
    service = DefectDetectionService(model=detector, device="cpu")

    result = service.detect_defect(_image_bytes())

    # eval() is set once at load time; the service must not flip it per request
    # because it is called from worker threads.
    assert not detector.eval_called
    assert result["defect_type"] == "scratches"
    assert result["confidence"] == 0.91
    assert result["detection_threshold"] == 0.5
    assert [d["defect_type"] for d in result["detections"]] == ["scratches", "patches"]


def test_filters_detections_below_threshold():
    detector = FakeDetector(
        [
            _prediction(
                boxes=[[10, 10, 50, 50]],
                labels=[4],
                scores=[0.30],
            )
        ]
    )
    service = DefectDetectionService(model=detector, score_threshold=0.5)

    result = service.detect_defect(_image_bytes())

    assert result == {
        "defect_type": "no_defect",
        "confidence": 0.0,
        "detection_threshold": 0.5,
        "detections": [],
    }


def test_ignores_background_class():
    detector = FakeDetector(
        [
            _prediction(
                boxes=[[0, 0, 10, 10]],
                labels=[0],
                scores=[0.99],
            )
        ]
    )
    service = DefectDetectionService(model=detector)

    result = service.detect_defect(_image_bytes())

    assert result["defect_type"] == "no_defect"
    assert result["detections"] == []


def test_invalid_image_bytes_raise_value_error():
    service = DefectDetectionService(model=FakeDetector([]))

    with pytest.raises(ValueError):
        service.detect_defect(b"not an image")


def test_score_threshold_read_from_env(monkeypatch):
    monkeypatch.setenv("DEFECT_SCORE_THRESHOLD", "0.7")
    service = DefectDetectionService(model=FakeDetector([]))

    assert service.score_threshold == 0.7


def test_rejects_image_over_pixel_limit():
    service = DefectDetectionService(model=FakeDetector([]), max_pixels=100 * 100)

    with pytest.raises(ImageTooLargeError):
        service.detect_defect(_image_bytes())  # 200x200


def test_exif_orientation_is_normalised_before_inference():
    # 200x100 JPEG tagged Orientation=6 renders as 100x200 (portrait) in a
    # browser; the tensor handed to the model must match that orientation.
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), color=(128, 128, 128)).save(
        buffer, format="JPEG", exif=exif
    )
    detector = FakeDetector([_prediction(boxes=[], labels=[], scores=[])])
    service = DefectDetectionService(model=detector)

    service.detect_defect(buffer.getvalue())

    # CHW tensor for a 100 (w) x 200 (h) transposed image.
    assert detector.input_shapes == [(3, 200, 100)]
