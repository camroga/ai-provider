"""Tests for the app-wide request body cap and health detail."""

import asyncio
import json

from fastapi.testclient import TestClient

from api.main import (
    MAX_REQUEST_BODY_BYTES_ENV,
    ROOT_DIR,
    RequestBodyLimitMiddleware,
    _short_error,
    create_app,
)


def _multipart_payload(size: int):
    boundary = b"----testboundary"
    body = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="image"; filename="surface.jpg"\r\n'
        b"Content-Type: image/jpeg\r\n\r\n"
        + b"x" * size
        + b"\r\n--" + boundary + b"--\r\n"
    )
    return boundary, body


def test_rejects_declared_content_length_over_cap(monkeypatch):
    monkeypatch.setenv(MAX_REQUEST_BODY_BYTES_ENV, "2048")
    client = TestClient(create_app())
    boundary, body = _multipart_payload(4096)

    response = client.post(
        "/api/v1/defect-detection",
        content=body,
        headers={"content-type": f"multipart/form-data; boundary={boundary.decode()}"},
    )

    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"]


def test_counts_streamed_bytes_when_content_length_is_absent():
    sent = []
    chunks = [
        {"type": "http.request", "body": b"x" * 600, "more_body": True},
        {"type": "http.request", "body": b"x" * 600, "more_body": False},
    ]
    consumed = False

    async def app(scope, receive, send):
        nonlocal consumed
        while True:
            message = await receive()
            consumed = True
            if not message.get("more_body"):
                break

    async def receive():
        return chunks.pop(0)

    async def send(message):
        sent.append(message)

    middleware = RequestBodyLimitMiddleware(app, max_body_bytes=1000)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/defect-detection",
        "headers": [],
    }

    asyncio.run(middleware(scope, receive, send))

    assert consumed is True
    assert sent[0]["status"] == 413
    assert (b"content-type", b"application/json") in sent[0]["headers"]
    assert "1000" in json.loads(sent[1]["body"])["detail"]


def test_body_under_cap_reaches_the_route(monkeypatch):
    monkeypatch.setenv(MAX_REQUEST_BODY_BYTES_ENV, "4096")
    client = TestClient(create_app())
    boundary, body = _multipart_payload(32)

    response = client.post(
        "/api/v1/defect-detection",
        content=body,
        headers={"content-type": f"multipart/form-data; boundary={boundary.decode()}"},
    )

    # No lifespan in TestClient, so the service is None -> 503, not 413.
    assert response.status_code == 503


def test_health_reports_defect_service_ready():
    app = create_app()
    app.state.defect_detection_service = object()

    response = TestClient(app).get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["services"]["defect_detection"] == {
        "status": "ready",
        "reason": None,
    }


def test_health_reports_unavailable_defect_service_with_reason():
    app = create_app()
    app.state.defect_detection_service = None
    app.state.defect_detection_error = (
        "pruned_model_40.pth is a git-lfs pointer, run git lfs pull"
    )

    response = TestClient(app).get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["services"]["defect_detection"] == {
        "status": "unavailable",
        "reason": "pruned_model_40.pth is a git-lfs pointer, run git lfs pull",
    }


def test_short_error_strips_absolute_repo_path_and_traceback_lines():
    exc = FileNotFoundError(
        f"Defect detector weights not found at {ROOT_DIR}/models/pruning/pruned_model_40.pth\n"
        "Traceback (most recent call last)"
    )

    reason = _short_error(exc)

    assert str(ROOT_DIR) not in reason
    assert "\n" not in reason
    assert reason == (
        "Defect detector weights not found at models/pruning/pruned_model_40.pth"
    )
