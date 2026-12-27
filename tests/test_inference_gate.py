"""Tests for the defect-detection inference gate (loop-side admission control)."""

import asyncio
import io
import threading
import time
from collections import Counter

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from api.get_defect_detection_image import (
    DEFAULT_INFERENCE_MAX_WAIT_SECONDS,
    GATE_STATE_ATTR,
    INFERENCE_MAX_WAIT_SECONDS_ENV,
    InferenceGate,
    router,
)


class SlowService:
    """Stand-in detector that sleeps for a fixed time on the worker thread."""

    def __init__(self, delay: float = 0.0, exc: Exception | None = None):
        self.delay = delay
        self.exc = exc
        self.calls = 0

    def detect_defect(self, image_bytes: bytes) -> dict:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.exc is not None:
            raise self.exc
        return {"defect_type": "scratches", "confidence": 0.9, "detections": []}


class BusyGate:
    """Gate whose only slot is permanently taken; never bound to a loop."""

    max_wait_seconds = 0.01
    in_flight = 1
    rejected = 1
    accepted = 0

    async def acquire(self) -> float | None:
        return None

    def release(self) -> None:  # pragma: no cover - must never be reached
        raise AssertionError("release() called without an acquired permit")


def _make_app(service, gate=None) -> FastAPI:
    app = FastAPI()
    app.state.defect_detection_service = service
    if gate is not None:
        setattr(app.state, GATE_STATE_ATTR, gate)
    app.include_router(router, prefix="/api/v1")
    return app


def _files() -> dict:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(buffer, format="JPEG")
    buffer.seek(0)
    return {"image": ("surface.jpg", buffer, "image/jpeg")}


# ---------------------------------------------------------------------------
# Gate unit behaviour
# ---------------------------------------------------------------------------

def test_gate_admits_one_inference_and_times_out_the_next():
    async def scenario():
        gate = InferenceGate(max_concurrency=1, max_wait_seconds=0.05)

        first = await gate.acquire()
        assert first is not None and first < 0.05
        assert gate.in_flight == 1 and gate.accepted == 1

        started = time.perf_counter()
        assert await gate.acquire() is None
        assert time.perf_counter() - started >= 0.04
        assert gate.rejected == 1 and gate.accepted == 1
        assert gate.in_flight == 1

        gate.release()
        assert gate.in_flight == 0

        # The slot is reusable once released.
        assert await gate.acquire() is not None
        gate.release()

    asyncio.run(scenario())


def test_gate_from_env_defaults_when_unset(monkeypatch):
    monkeypatch.delenv(INFERENCE_MAX_WAIT_SECONDS_ENV, raising=False)

    gate = InferenceGate.from_env()

    assert gate.max_wait_seconds == pytest.approx(DEFAULT_INFERENCE_MAX_WAIT_SECONDS)


@pytest.mark.parametrize("raw", ["not-a-number", "-1", "0", "nan", "inf", "-inf", "1e999"])
def test_gate_from_env_ignores_invalid_values(monkeypatch, raw):
    monkeypatch.setenv(INFERENCE_MAX_WAIT_SECONDS_ENV, raw)

    gate = InferenceGate.from_env()

    assert gate.max_wait_seconds == pytest.approx(DEFAULT_INFERENCE_MAX_WAIT_SECONDS)


def test_gate_from_env_honours_a_valid_wait(monkeypatch):
    monkeypatch.setenv(INFERENCE_MAX_WAIT_SECONDS_ENV, "0.25")

    gate = InferenceGate.from_env()

    assert gate.max_wait_seconds == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Route + gate wiring
# ---------------------------------------------------------------------------

def test_route_takes_and_releases_the_permit():
    gate = InferenceGate(max_concurrency=1, max_wait_seconds=0.05)
    service = SlowService()
    client = TestClient(_make_app(service, gate))

    response = client.post("/api/v1/defect-detection", files=_files())

    assert response.status_code == 200
    assert service.calls == 1
    assert gate.accepted == 1 and gate.rejected == 0
    assert gate.in_flight == 0


def test_route_releases_the_permit_when_the_service_raises():
    gate = InferenceGate(max_concurrency=1, max_wait_seconds=0.05)
    service = SlowService(exc=RuntimeError("boom"))
    client = TestClient(_make_app(service, gate))

    response = client.post("/api/v1/defect-detection", files=_files())

    assert response.status_code == 500
    assert gate.in_flight == 0


def test_route_returns_503_with_retry_after_when_gate_is_busy():
    service = SlowService()
    client = TestClient(_make_app(service, BusyGate()))

    response = client.post("/api/v1/defect-detection", files=_files())

    assert response.status_code == 503
    detail = response.json()["detail"]
    # app.js renders err.detail directly: it must be a plain string.
    assert isinstance(detail, str) and detail
    assert response.headers["retry-after"] == "1"
    # The request must not reach the detector thread at all.
    assert service.calls == 0


def test_second_concurrent_request_is_rejected_with_503():
    gate = InferenceGate(max_concurrency=1, max_wait_seconds=0.05)
    service = SlowService(delay=0.3)
    app = _make_app(service, gate)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            first = asyncio.create_task(ac.post("/api/v1/defect-detection", files=_files()))
            await asyncio.sleep(0.05)  # let the first request take the slot
            second = await ac.post("/api/v1/defect-detection", files=_files())
            assert second.status_code == 503
            assert second.headers["retry-after"] == "1"
            assert (await first).status_code == 200
        # Only the admitted request reached the detector.
        assert service.calls == 1
        assert gate.accepted == 1 and gate.rejected == 1
        assert gate.in_flight == 0

    asyncio.run(scenario())


def test_route_releases_the_permit_when_the_request_is_aborted():
    """A client that goes away must not leak the permit.

    Pins the assumption that release stays tied to the worker finishing: even
    if the handler await is cancelled, a later request can still take the slot.
    """
    gate = InferenceGate(max_concurrency=1, max_wait_seconds=0.05)
    service = SlowService(delay=0.2)
    app = _make_app(service, gate)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    ac.post("/api/v1/defect-detection", files=_files()), timeout=0.05
                )
        # Give the worker thread time to unwind before checking the permit.
        await asyncio.sleep(0.25)
        assert gate.in_flight == 0
        assert await gate.acquire() is not None
        gate.release()

    asyncio.run(scenario())


def test_create_app_attaches_the_gate_to_app_state(monkeypatch):
    monkeypatch.delenv(INFERENCE_MAX_WAIT_SECONDS_ENV, raising=False)
    from api.main import create_app

    app = create_app()

    gate = getattr(app.state, GATE_STATE_ATTR, None)
    assert isinstance(gate, InferenceGate)
    assert gate.max_wait_seconds == pytest.approx(DEFAULT_INFERENCE_MAX_WAIT_SECONDS)


# ---------------------------------------------------------------------------
# Incident regression: a burst past the anyio threadpool limiter
# ---------------------------------------------------------------------------

def test_burst_past_threadpool_limit_does_not_starve_health(monkeypatch):
    """Pins the property the gate exists for.

    anyio's default threadpool limiter has 40 tokens. One admitted inference
    parks on the event while 44 more requests arrive; if admission control
    lived inside the worker thread (the pre-fix semaphore), those requests
    would hold worker tokens and /api/v1/health (a sync route that needs a
    token) could not answer until the event was released. With the gate on
    the event loop the waiting requests are rejected with 503 holding no
    token, so health answers while the burst is still blocked.
    """
    monkeypatch.setenv(INFERENCE_MAX_WAIT_SECONDS_ENV, "0.2")
    from api.main import create_app

    release = threading.Event()
    entered = threading.Event()

    class BlockingService:
        def __init__(self) -> None:
            self.calls = 0

        def detect_defect(self, image_bytes: bytes) -> dict:
            self.calls += 1
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("test stub was never released")
            return {"defect_type": "scratches", "confidence": 0.9, "detections": []}

    app = create_app()
    service = BlockingService()
    app.state.defect_detection_service = service
    gate = getattr(app.state, GATE_STATE_ATTR)
    assert gate.max_wait_seconds == pytest.approx(0.2)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", timeout=15.0
        ) as ac:
            burst = [
                asyncio.create_task(ac.post("/api/v1/defect-detection", files=_files()))
                for _ in range(45)
            ]
            try:
                # Wait until the single admitted request is parked in the worker.
                assert await asyncio.to_thread(entered.wait, 5.0)
                started = time.perf_counter()
                health = await ac.get("/api/v1/health")
                elapsed = time.perf_counter() - started
                assert health.status_code == 200
                assert elapsed < 0.5, f"/health starved: took {elapsed:.2f}s"
                # Let the 44 waiters burn their 0.2 s budget while the worker
                # is still held; their rejection is what keeps the burst off
                # the threadpool. Poll rather than sleep a fixed amount so the
                # sequencing is not machine-speed dependent.
                deadline = time.perf_counter() + 5.0
                while gate.rejected < 44 and time.perf_counter() < deadline:
                    await asyncio.sleep(0.01)
                assert gate.rejected == 44, gate.rejected
                assert gate.in_flight == 1, gate.in_flight
                assert service.calls == 1, service.calls
            finally:
                release.set()
            responses = await asyncio.gather(*burst)
        codes = Counter(r.status_code for r in responses)
        assert codes[200] == 1, codes
        assert codes[503] == 44, codes
        assert all(r.headers.get("retry-after") == "1" for r in responses if r.status_code == 503)
        assert gate.in_flight == 0

    asyncio.run(scenario())
