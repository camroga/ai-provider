"""Turn the defect detector's Jupyter notebook into a render-ready payload.

The dashboard shows the training notebook next to the live defect detection
service so the path from experiment to served checkpoint is visible. Notebooks
are nbformat 4 JSON documents; this module maps them to a small, sanitised
structure the UI can draw without a Jupyter install or a third-party
notebook renderer.

Sanitisation rules (a notebook is repo content, but it is still HTML that
ends up in the page):
- Markdown cells are rendered with Python-Markdown and the resulting HTML is
  passed through a tag allow-list: only structural markdown tags survive,
  script/style-like elements are dropped with their contents, and links keep
  only http/https/mailto hrefs or relative paths (protocol-relative
  ``//host`` links are treated as external and lose their href).
- Code source and text outputs are returned as plain strings; the UI assigns
  them with ``textContent``.
- Only ``image/png`` and ``image/jpeg`` outputs are embedded (as data URIs)
  and only after their base64 validates. SVG, HTML and widget outputs are
  dropped.

Size is bounded at every level so a runaway notebook cannot turn the
endpoint into a multi-megabyte response: file size, cell count, output
count per cell and text length per output all have caps.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import Annotated, Any, Literal, Union
from urllib.parse import urlsplit

import markdown as md
from pydantic import BaseModel, ConfigDict, Field

MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024
MAX_SIDECAR_BYTES = 256 * 1024
MAX_CELLS = 400
MAX_OUTPUTS_PER_CELL = 12
MAX_OUTPUT_TEXT_CHARS = 4000
IMAGE_MIME_TYPES = ("image/png", "image/jpeg")

# Authoritative metadata for the checkpoint the defect service actually loads
# (see pruned_model_40.json). The notebook is the training log; this sidecar is
# the source of the numbers shown as "served model" in the dashboard header.
SIDECAR_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "pruning" / "pruned_model_40.json"
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_MARKDOWN_EXTENSIONS = ["fenced_code", "tables", "sane_lists"]

# Elements a markdown cell may produce. Anything else is unwrapped to its
# text (or dropped entirely for _DROP_CONTENT_TAGS).
_ALLOWED_TAGS = frozenset(
    {
        "p", "br", "hr",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li",
        "strong", "em", "b", "i",
        "code", "pre", "blockquote",
        "a",
        "table", "thead", "tbody", "tr", "th", "td",
    }
)
_DROP_CONTENT_TAGS = frozenset(
    {"script", "style", "iframe", "object", "embed", "noscript", "template",
     "svg", "math", "head", "title"}
)
_SAFE_LINK_SCHEMES = frozenset({"http", "https", "mailto"})


class NotebookError(Exception):
    """The notebook asset is missing, unreadable, oversized or invalid."""


class _Sanitizer(HTMLParser):
    """Rebuild markdown-generated HTML using only allow-listed tags.

    Text and entity references are re-emitted escaped, so the only markup in
    the output is the tags this class writes itself.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self._drop_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _DROP_CONTENT_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth or tag not in _ALLOWED_TAGS:
            return
        if tag == "a":
            href = dict(attrs).get("href")
            if href and _is_safe_link(href):
                self.parts.append(
                    f'<a href="{escape(href, quote=True)}" '
                    'target="_blank" rel="noopener noreferrer">'
                )
            else:
                self.parts.append("<a>")
            return
        self.parts.append(f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._drop_depth or tag not in _ALLOWED_TAGS:
            return
        if tag in ("br", "hr"):
            self.parts.append(f"<{tag}>")

    def handle_endtag(self, tag: str) -> None:
        if tag in _DROP_CONTENT_TAGS:
            if self._drop_depth:
                self._drop_depth -= 1
            return
        if self._drop_depth or tag not in _ALLOWED_TAGS or tag in ("br", "hr"):
            return
        self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if not self._drop_depth:
            self.parts.append(escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if not self._drop_depth:
            self.parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._drop_depth:
            self.parts.append(f"&#{name};")


def _is_safe_link(href: str) -> bool:
    """Allow absolute http(s)/mailto links and relative paths, nothing else.

    A protocol-relative ``//host/path`` URL has no scheme but is still an
    external link, so it is rejected along with javascript:/data:/etc.

    Leading/trailing whitespace is stripped and any remaining control
    character (C0 or DEL) rejects the link outright: browsers strip tab/CR/LF
    inside a URL before parsing, so ``"java\\tscript:alert(1)"`` would be
    executed even though ``urlsplit`` sees no scheme. ``urlsplit`` only
    started stripping leading whitespace in Python 3.10, so the explicit
    strip keeps this check independent of the interpreter version.
    """
    if not isinstance(href, str):
        return False
    href = href.strip()
    if not href or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in href):
        return False
    try:
        parts = urlsplit(href)
    except ValueError:
        return False
    if parts.scheme:
        return parts.scheme.lower() in _SAFE_LINK_SCHEMES
    return not parts.netloc


def render_markdown(text: str) -> str:
    """Convert a markdown cell to HTML, dropping raw HTML and unsafe links."""
    rendered = md.markdown(text, extensions=_MARKDOWN_EXTENSIONS, output_format="html")
    parser = _Sanitizer()
    parser.feed(rendered)
    parser.close()
    return "".join(parser.parts)


def _join_text(value: Any) -> str:
    """nbformat stores source/text as a string or a list of line strings."""
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    if isinstance(value, str):
        return value
    return ""


def _strip_controls(text: str) -> str:
    text = _ANSI_RE.sub("", text)
    return _CONTROL_RE.sub("", text)


def _collapse_carriage_returns(text: str) -> str:
    """Keep only the final state of progress-bar lines.

    tqdm writes ``progress\\rprogress\\r...`` on one line; taking what follows
    the last ``\\r`` per line shows the finished bar instead of every frame.
    """
    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.rsplit("\r", 1)[-1].rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _clip(text: str, limit: int = MAX_OUTPUT_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n... [{len(text) - limit} more chars]"
    return text[: limit - len(marker)].rstrip() + marker


def _render_image(data: dict[str, Any]) -> dict[str, str] | None:
    for mime in IMAGE_MIME_TYPES:
        if mime not in data:
            continue
        payload = re.sub(r"\s+", "", _join_text(data[mime]))
        if not payload:
            continue
        try:
            base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            continue
        return {
            "type": "image",
            "mime_type": mime,
            "data_uri": f"data:{mime};base64,{payload}",
        }
    return None


def _render_outputs(raw_outputs: Any) -> tuple[list[dict[str, Any]], int]:
    outputs: list[dict[str, Any]] = []
    images = 0
    if not isinstance(raw_outputs, list):
        return outputs, images

    for raw in raw_outputs:
        if len(outputs) >= MAX_OUTPUTS_PER_CELL:
            break
        if not isinstance(raw, dict):
            continue
        kind = raw.get("output_type")

        if kind == "stream":
            text = _strip_controls(_join_text(raw.get("text")))
            text = _collapse_carriage_returns(text)
            if text:
                outputs.append(
                    {
                        "type": "text",
                        "name": str(raw.get("name") or "stdout"),
                        "text": _clip(text),
                    }
                )
        elif kind in ("execute_result", "display_data"):
            data = raw.get("data")
            if not isinstance(data, dict):
                continue
            image = _render_image(data)
            if image is not None:
                images += 1
                outputs.append(image)
            elif "text/plain" in data:
                text = _strip_controls(_join_text(data["text/plain"])).strip("\n")
                if text:
                    outputs.append(
                        {"type": "text", "name": "result", "text": _clip(text)}
                    )
        elif kind == "error":
            ename = _strip_controls(str(raw.get("ename") or "Error"))
            evalue = _strip_controls(str(raw.get("evalue") or ""))
            frames = [
                _strip_controls(frame)
                for frame in raw.get("traceback", [])
                if isinstance(frame, str)
            ]
            headline = f"{ename}: {evalue}" if evalue else ename
            text = "\n".join(part for part in [headline, *frames] if part)
            outputs.append({"type": "error", "ename": ename, "text": _clip(text)})

    return outputs, images


def render_notebook(document: dict[str, Any]) -> dict[str, Any]:
    """Map a parsed notebook document to cells the dashboard can render."""
    raw_cells = document.get("cells")
    if not isinstance(raw_cells, list):
        raise NotebookError("notebook has no cells list")

    cells: list[dict[str, Any]] = []
    markdown_cells = 0
    code_cells = 0
    images = 0

    for raw in raw_cells[:MAX_CELLS]:
        if not isinstance(raw, dict):
            continue
        cell_type = raw.get("cell_type")
        source = _join_text(raw.get("source"))

        if cell_type == "markdown":
            if not source.strip():
                continue
            markdown_cells += 1
            cells.append({"type": "markdown", "html": render_markdown(source)})
        elif cell_type == "code":
            outputs, cell_images = _render_outputs(raw.get("outputs"))
            if not source.strip() and not outputs:
                continue
            code_cells += 1
            images += cell_images
            execution_count = raw.get("execution_count")
            cells.append(
                {
                    "type": "code",
                    "execution_count": (
                        execution_count if isinstance(execution_count, int) else None
                    ),
                    "source": source.rstrip("\n"),
                    "outputs": outputs,
                }
            )

    return {
        "summary": {
            "cells": len(cells),
            "markdown_cells": markdown_cells,
            "code_cells": code_cells,
            "images": images,
            "truncated": len(raw_cells) > MAX_CELLS,
        },
        "cells": cells,
    }


def load_notebook(path: Path) -> dict[str, Any]:
    """Read and parse an .ipynb file, enforcing the size cap."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise NotebookError(f"notebook not found: {path.name}") from exc
    if size > MAX_NOTEBOOK_BYTES:
        raise NotebookError(
            f"notebook {path.name} is {size} bytes, over the {MAX_NOTEBOOK_BYTES} byte cap"
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NotebookError(f"notebook is not readable JSON: {path.name}") from exc
    if not isinstance(document, dict):
        raise NotebookError(f"notebook JSON is not an object: {path.name}")
    return document


def _sidecar_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NotebookError(f"model sidecar is missing a numeric {label}")
    number = float(value)
    if not math.isfinite(number):
        raise NotebookError(f"model sidecar {label} is not finite")
    return number


def _sidecar_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NotebookError(f"model sidecar is missing a text {label}")
    return value.strip()


def model_payload(path: Path | None = None) -> dict[str, Any]:
    """Read the served checkpoint's metadata sidecar (``pruned_model_40.json``).

    Only the fields the dashboard header renders are kept. A missing or
    unreadable sidecar is a ``NotebookError`` so the route fails closed (503)
    instead of showing a notebook with no authoritative model numbers.
    """
    sidecar = SIDECAR_PATH if path is None else path
    try:
        size = sidecar.stat().st_size
    except OSError as exc:
        raise NotebookError(f"model sidecar not found: {sidecar.name}") from exc
    if size > MAX_SIDECAR_BYTES:
        raise NotebookError(
            f"model sidecar {sidecar.name} is {size} bytes, over the {MAX_SIDECAR_BYTES} byte cap"
        )
    try:
        document = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NotebookError(f"model sidecar is not readable JSON: {sidecar.name}") from exc
    if not isinstance(document, dict):
        raise NotebookError(f"model sidecar JSON is not an object: {sidecar.name}")

    pruning = document.get("pruning")
    test_metrics = document.get("test_metrics")
    if not isinstance(pruning, dict) or not isinstance(test_metrics, dict):
        raise NotebookError("model sidecar is missing pruning/test_metrics")
    shipped = test_metrics.get("shipped_pruned")
    baseline = test_metrics.get("baseline_best_model")
    if not isinstance(shipped, dict) or not isinstance(baseline, dict):
        raise NotebookError("model sidecar is missing the shipped/baseline metrics")

    ratio = _sidecar_number(pruning.get("ratio"), "pruning.ratio")
    if not 0.0 <= ratio <= 1.0:
        raise NotebookError("model sidecar pruning.ratio is outside [0, 1]")
    sparse_storage = pruning.get("sparse_storage")
    if not isinstance(sparse_storage, bool):
        raise NotebookError("model sidecar is missing boolean pruning.sparse_storage")

    return {
        "artifact": _sidecar_string(document.get("artifact"), "artifact"),
        "pruning": {"ratio": ratio, "sparse_storage": sparse_storage},
        "test_metrics": {
            "dataset": _sidecar_string(test_metrics.get("dataset"), "test_metrics.dataset"),
            "split": _sidecar_string(test_metrics.get("split"), "test_metrics.split"),
            "shipped_pruned": {
                "map": _sidecar_number(shipped.get("map"), "shipped_pruned.map"),
                "map_50": _sidecar_number(shipped.get("map_50"), "shipped_pruned.map_50"),
                "map_75": _sidecar_number(shipped.get("map_75"), "shipped_pruned.map_75"),
            },
            "baseline_best_model": {
                "map": _sidecar_number(baseline.get("map"), "baseline_best_model.map"),
                "map_50": _sidecar_number(baseline.get("map_50"), "baseline_best_model.map_50"),
            },
        },
    }


def notebook_payload(path: Path, sidecar_path: Path | None = None) -> dict[str, Any]:
    """Build the full API payload for the dashboard notebook panel."""
    document = load_notebook(path)
    rendered = render_notebook(document)
    metadata = document.get("metadata")
    language = None
    if isinstance(metadata, dict):
        language_info = metadata.get("language_info")
        if isinstance(language_info, dict):
            language = language_info.get("name")
    return {
        "filename": path.name,
        "format": f"{document.get('nbformat', 4)}.{document.get('nbformat_minor', 0)}",
        "language": language if isinstance(language, str) else "python",
        "model": model_payload(sidecar_path),
        "summary": rendered["summary"],
        "cells": rendered["cells"],
    }


# ─── Response contract ───────────────────────────────────────
#
# The route declares ``response_model=NotebookResponse`` so /docs publishes the
# JSON shape ("Data format: JSON"). The route returns the validated model (not
# a JSONResponse) — FastAPI skips response validation for raw Response objects.


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NotebookMarkdownCell(_Contract):
    type: Literal["markdown"]
    html: str


class NotebookImageOutput(_Contract):
    type: Literal["image"]
    mime_type: Literal["image/png", "image/jpeg"]
    data_uri: str


class NotebookTextOutput(_Contract):
    type: Literal["text"]
    name: str
    text: str


class NotebookErrorOutput(_Contract):
    type: Literal["error"]
    ename: str
    text: str


NotebookOutput = Annotated[
    Union[NotebookImageOutput, NotebookTextOutput, NotebookErrorOutput],
    Field(discriminator="type"),
]


class NotebookCodeCell(_Contract):
    type: Literal["code"]
    execution_count: int | None
    source: str
    outputs: list[NotebookOutput]


NotebookCell = Annotated[
    Union[NotebookMarkdownCell, NotebookCodeCell],
    Field(discriminator="type"),
]


class NotebookSummary(_Contract):
    cells: int
    markdown_cells: int
    code_cells: int
    images: int
    truncated: bool


class ModelPruning(_Contract):
    ratio: float = Field(ge=0.0, le=1.0)
    sparse_storage: bool


class ModelShippedMetrics(_Contract):
    map: float
    map_50: float
    map_75: float


class ModelBaselineMetrics(_Contract):
    map: float
    map_50: float


class ModelTestMetrics(_Contract):
    dataset: str
    split: str
    shipped_pruned: ModelShippedMetrics
    baseline_best_model: ModelBaselineMetrics


class ModelInfo(_Contract):
    artifact: str
    pruning: ModelPruning
    test_metrics: ModelTestMetrics


class NotebookResponse(_Contract):
    """Response of ``GET /api/v1/defect-detection/notebook``."""

    filename: str
    format: str
    language: str
    model: ModelInfo
    summary: NotebookSummary
    cells: list[NotebookCell]
