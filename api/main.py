import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.get_bill_information_from_image import router as bill_router
from api.get_defect_detection_image import (
    GATE_STATE_ATTR as DEFECT_GATE_STATE_ATTR,
    InferenceGate,
    router as defect_router,
)
from api.get_defect_detection_notebook import router as defect_notebook_router
from api.get_transcript_from_audio import router as transcript_router
from api.infrastructure.model_registry import model_registry
from api.services.bill_recognition_service import BillRecognitionService
from api.services.defect_detection_service import DefectDetectionService
from api.services.transcript_service import TranscriptService

# App-wide request body cap. 11 MB = the 10 MB upload limit of the image routes
# plus multipart overhead, so the route-level 10 MB rule still fires first for
# oversized images and keeps its more specific message.
DEFAULT_MAX_REQUEST_BODY_BYTES = 11 * 1024 * 1024
MAX_REQUEST_BODY_BYTES_ENV = "MAX_REQUEST_BODY_BYTES"


def _max_request_body_bytes() -> int:
    raw = os.getenv(MAX_REQUEST_BODY_BYTES_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_REQUEST_BODY_BYTES
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning(
            "Ignoring invalid %s=%r; using %d bytes",
            MAX_REQUEST_BODY_BYTES_ENV,
            raw,
            DEFAULT_MAX_REQUEST_BODY_BYTES,
        )
        return DEFAULT_MAX_REQUEST_BODY_BYTES
    return value


class RequestBodyLimitMiddleware:
    """Enforce a byte cap on request bodies before multipart parsing.

    Starlette's multipart parser spools each file part to a temporary file with
    no size limit (``max_part_size`` applies to form fields only), and FastAPI
    resolves ``File(...)`` via ``request.form()`` before the endpoint body runs —
    so a per-route check on ``UploadFile.read()`` happens after the whole upload
    was already buffered to disk. This pure-ASGI middleware rejects on the
    declared ``Content-Length`` when present, and otherwise counts the bytes as
    they stream in (covering chunked uploads), returning a JSON 413.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = self._content_length(scope)
        if content_length is not None and content_length > self.max_body_bytes:
            await self._reject(scope, send)
            return

        received = 0
        rejected = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request" and not rejected:
                received += len(message.get("body", b""))
                if received > self.max_body_bytes and not response_started:
                    rejected = True
                    self._log_rejection(scope)
                    # Send the 413 here: raising from receive() would be caught
                    # by FastAPI's form parser and turned into a generic 400.
                    # Ending the stream as a disconnect stops the parser, and
                    # track_send drops whatever response the app tries next.
                    await self._send_413(send)
                    return {"type": "http.disconnect"}
            return message

        async def track_send(message: Message) -> None:
            nonlocal response_started
            if rejected:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, track_send)
        except Exception:
            if not rejected:
                raise

    @staticmethod
    def _content_length(scope: Scope) -> int | None:
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    return int(value)
                except ValueError:
                    return None
        return None

    def _log_rejection(self, scope: Scope) -> None:
        logger.warning(
            "Rejected %s %s: request body exceeds %d bytes",
            scope.get("method"),
            scope.get("path"),
            self.max_body_bytes,
        )

    async def _reject(self, scope: Scope, send: Send) -> None:
        self._log_rejection(scope)
        await self._send_413(send)

    async def _send_413(self, send: Send) -> None:
        body = json.dumps(
            {"detail": f"Request body exceeds the {self.max_body_bytes} byte limit"}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    # The body may not have been fully read: close instead of
                    # keeping the connection alive with unread bytes.
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _short_error(exc: BaseException) -> str:
    """One-line, repo-relative error reason suitable for /api/v1/health."""
    text = str(exc).strip() or type(exc).__name__
    reason = text.splitlines()[0].strip()
    repo_root = ROOT_DIR.rstrip(os.sep)
    reason = reason.replace(repo_root + os.sep, "").replace(repo_root, ".")
    if len(reason) > 200:
        reason = reason[:197] + "..."
    return reason


class NoCacheStaticFiles(StaticFiles):
    """Serve dashboard assets without client caching.

    Without an explicit Cache-Control header browsers apply heuristic caching,
    which can keep serving an old index.html / app.js after the UI changes and
    hide new panels until a hard refresh. The UI is tiny and local, so
    revalidating on every load is cheap and keeps the browser in sync with the
    code on disk.
    """

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "no-store"
        return response

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Project root for static files and model paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = os.path.join(ROOT_DIR, "models")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and services on startup."""
    logger.info("Initializing services...")
    
    # Initialize services with lazy-loaded models
    app.state.transcript_service = TranscriptService(
        vosk_model=model_registry.get_vosk_model()
    )
    app.state.bill_recognition_service = BillRecognitionService(
        ocr=model_registry.get_paddle_ocr()
    )
    # The defect detector is the heaviest dependency: if its checkpoint or
    # torchvision is unavailable, keep the other services up and let the route
    # return 503 rather than aborting startup.
    app.state.defect_detection_service = None
    app.state.defect_detection_error = None
    try:
        defect_service = DefectDetectionService(
            model=model_registry.get_defect_detector(),
            device=model_registry.get_defect_detector_device(),
        )
        defect_service.warmup()
        app.state.defect_detection_service = defect_service
    except Exception as exc:
        # Exposed through /api/v1/health so a 503 is diagnosable without the
        # server log. One line, repo-relative paths, no traceback.
        app.state.defect_detection_error = _short_error(exc)
        logger.error(
            "Defect detection service unavailable; /api/v1/defect-detection will return 503: %s",
            exc,
        )
    yield


def create_app() -> FastAPI:
    """Application factory."""
    app = FastAPI(
        title="AI Provider Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Reject oversized bodies before multipart parsing. Registered before the
    # request logger so the logger wraps it and records the 413 the client
    # actually receives (not the 400 the form parser would have produced).
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_bytes=_max_request_body_bytes(),
    )

    # Middleware: Request logging (outermost)
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        response = await call_next(request)
        logger.info(f"{request.method} {request.url.path} -> {response.status_code}")
        return response

    # Admission control for the defect detector: acquired on the event loop
    # before inference is offloaded, so a burst queues behind the bounded wait
    # (503 + Retry-After) instead of starving /health's threadpool tokens.
    # Built per app, not at import time — an asyncio.Semaphore that has blocked
    # is bound to the loop it blocked on.
    setattr(app.state, DEFECT_GATE_STATE_ATTR, InferenceGate.from_env())

    # Routers
    app.include_router(transcript_router, prefix="/api/v1")
    app.include_router(bill_router, prefix="/api/v1")
    app.include_router(defect_router, prefix="/api/v1")
    app.include_router(defect_notebook_router, prefix="/api/v1")

    # Health check: always 200 while the API process is up so the dashboard
    # footer stays "connected"; per-service state tells an operator why a
    # route may be returning 503.
    @app.get("/api/v1/health", tags=["Health"])
    def health(request: Request):
        defect_service = getattr(request.app.state, "defect_detection_service", None)
        if defect_service is not None:
            defect_state: dict[str, Any] = {"status": "ready", "reason": None}
        else:
            defect_state = {
                "status": "unavailable",
                "reason": getattr(request.app.state, "defect_detection_error", None)
                or "defect detection service not initialized",
            }
        return {
            "status": "healthy",
            "service": "AI Provider API",
            "services": {"defect_detection": defect_state},
        }

    # Static UI
    ui_dir = os.path.join(ROOT_DIR, "ui")
    if os.path.exists(ui_dir):
        app.mount("/", NoCacheStaticFiles(directory=ui_dir, html=True), name="ui")

    return app


app = create_app()