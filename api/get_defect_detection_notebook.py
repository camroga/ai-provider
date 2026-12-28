"""Presentation layer — Defect Detection notebook router.

The dashboard shows the training notebook next to the defect detection panel
so the path from experiment to served checkpoint is visible. These routes
expose that notebook:

- ``GET /api/v1/defect-detection/notebook`` returns a sanitised, render-ready
  JSON payload (see ``api.infrastructure.notebook_renderer``) for the UI.
- ``GET /api/v1/defect-detection/notebook/download`` serves the original
  ``.ipynb`` file so it can be opened in Jupyter.

The notebook path is fixed to the tracked repo file — no user input reaches
the filesystem — and the routes are independent of the model lifespan: the
notebook stays readable even when the detector failed to load (503 on
``POST /api/v1/defect-detection``).
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse

from api.infrastructure.notebook_renderer import (
    NotebookError,
    NotebookResponse,
    notebook_payload,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT_DIR / "models" / "pruning" / "defect_detection.ipynb"

# The raw file is a repo asset served only for download; the rendered payload
# has its own size caps in notebook_renderer.
NO_STORE_HEADERS = {"Cache-Control": "no-store"}

router = APIRouter(tags=["Defect Detection Notebook"])


@router.get(
    "/defect-detection/notebook",
    summary="Render the defect detection training notebook for the dashboard",
    response_description="Notebook cells (markdown HTML, code, outputs) plus the served model's metrics",
    response_model=NotebookResponse,
)
def get_defect_detection_notebook(response: Response) -> NotebookResponse:
    """Return the sanitised notebook payload used by the dashboard panel.

    Returns the validated ``NotebookResponse`` (not a ``JSONResponse``) so
    FastAPI actually enforces the schema; the header is set on the injected
    ``Response``. The ``model`` block comes from ``pruned_model_40.json``; a
    missing or unreadable sidecar fails closed with 503 rather than showing a
    notebook whose authoritative model numbers are unknown.
    """
    try:
        payload = notebook_payload(NOTEBOOK_PATH)
    except NotebookError as exc:
        logger.error("Defect detection notebook unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"Defect detection notebook unavailable: {exc}",
        ) from exc
    response.headers["Cache-Control"] = "no-store"
    return NotebookResponse.model_validate(payload)


@router.get(
    "/defect-detection/notebook/download",
    summary="Download the defect detection training notebook (.ipynb)",
    response_description="The original Jupyter notebook file",
)
def download_defect_detection_notebook() -> FileResponse:
    """Serve the original .ipynb so it can be opened in Jupyter."""
    if not NOTEBOOK_PATH.is_file():
        raise HTTPException(status_code=404, detail="Defect detection notebook not found")
    return FileResponse(
        NOTEBOOK_PATH,
        media_type="application/x-ipynb+json",
        filename=NOTEBOOK_PATH.name,
        headers=NO_STORE_HEADERS,
    )
