# import logging
# import os

# from fastapi import FastAPI, Request
# from fastapi.staticfiles import StaticFiles

# from api.get_bill_information_from_image import router as bill_router
# from api.get_transcript_from_audio import router as transcript_router

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# def create_app() -> FastAPI:
#     """Application factory for FastAPI."""
#     app = FastAPI(
#         title="AI Provider Service",
#         description="API for processing audio transcription and bill/invoice recognition using AI models.",
#         version="1.0.0",
#     )

#     # ------------------------------------------------------------------
#     # Middleware
#     # ------------------------------------------------------------------
#     @app.middleware("http")
#     async def log_errors(request: Request, call_next):
#         try:
#             response = await call_next(request)
#             logger.info(f"{request.method} {request.url.path} -> {response.status_code}")
#             return response
#         except Exception as e:
#             logger.exception(f"Unhandled error on {request.method} {request.url.path}: {e}")
#             raise

#     # ------------------------------------------------------------------
#     # Routers
#     # ------------------------------------------------------------------
#     app.include_router(transcript_router, prefix="/api/v1")
#     app.include_router(bill_router, prefix="/api/v1")

#     # ------------------------------------------------------------------
#     # Health
#     # ------------------------------------------------------------------
#     @app.get("/api/v1/health", tags=["Health"])
#     def read_root():
#         return {"status": "healthy", "service": "AI Provider API"}

#     # ------------------------------------------------------------------
#     # Static UI
#     # ------------------------------------------------------------------
#     ui_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
#     logger.info(f"UI directory: {ui_dir}")
#     logger.info(f"UI exists: {os.path.exists(ui_dir)}")
#     if os.path.exists(ui_dir):
#         app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

#     return app


# app = create_app()

import logging
from fastapi import FastAPI, Request
from api.get_transcript_from_audio import router as transcript_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Provider Service",
    description="API for processing audio transcription and bill/invoice recognition using AI models.",
    version="1.0.0",
)

@app.middleware("http")
async def log_errors(request: Request, call_next):
    try:
        response = await call_next(request)
        logger.info(f"{request.method} {request.url.path} -> {response.status_code}")
        return response
    except Exception as e:
        logger.exception(f"Unhandled error on {request.method} {request.url.path}: {e}")
        raise

app.include_router(transcript_router, prefix="/api/v1")

@app.get("/api/v1/health", tags=["Health"])
def read_root():
    return {"status": "healthy", "service": "AI Provider API"}