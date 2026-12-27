"""Tests for the defect notebook viewer (API + renderer + dashboard wiring).

The dashboard shows ``models/pruning/defect_detection.ipynb`` next to the
defect detection panel. These tests cover the two notebook endpoints, the
sanitisation rules of the renderer, and that the static UI actually wires the
notebook panel in. Like ``test_static_assets.py`` they build the app without
the lifespan context manager so no models are loaded.
"""

import base64
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.infrastructure import notebook_renderer
from api.infrastructure.notebook_renderer import (
    MAX_CELLS,
    MAX_OUTPUT_TEXT_CHARS,
    NotebookError,
    notebook_payload,
    render_markdown,
    render_notebook,
)
from api.main import create_app

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "models" / "pruning" / "defect_detection.ipynb"


def _client() -> TestClient:
    # No `with` block on purpose: lifespan/startup loads the ML models.
    return TestClient(create_app())


def _write_notebook(path, cells):
    path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {"language_info": {"name": "python"}},
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )
    return path


def _code_cell(source="x = 1", outputs=None, execution_count: int | None = 1):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source,
        "execution_count": execution_count,
        "outputs": outputs or [],
    }


def _markdown_cell(source="### Title"):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


# ─── Endpoint: rendered notebook ─────────────────────────────


def test_notebook_endpoint_returns_renderable_payload():
    response = _client().get("/api/v1/defect-detection/notebook")

    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store"

    payload = response.json()
    assert payload["filename"] == "defect_detection.ipynb"
    assert payload["language"] == "python"
    assert payload["format"].startswith("4.")
    assert len(payload["cells"]) > 40

    summary = payload["summary"]
    markdown_cells = [c for c in payload["cells"] if c["type"] == "markdown"]
    code_cells = [c for c in payload["cells"] if c["type"] == "code"]
    images = [
        output
        for cell in code_cells
        for output in cell["outputs"]
        if output["type"] == "image"
    ]

    assert summary["markdown_cells"] == len(markdown_cells)
    assert summary["code_cells"] == len(code_cells)
    assert summary["images"] == len(images)
    assert summary["cells"] == len(payload["cells"])
    assert summary["truncated"] is False

    # The notebook is the training story behind the service, so both the
    # narrative markdown and the recorded outputs must survive rendering.
    assert images, "expected at least one recorded figure"
    for output in images:
        assert output["mime_type"] in ("image/png", "image/jpeg")
        assert output["data_uri"].startswith(f"data:{output['mime_type']};base64,")
        base64.b64decode(output["data_uri"].split(",", 1)[1], validate=True)

    assert any(output["type"] == "text" and output["text"] for cell in code_cells
               for output in cell["outputs"])
    assert any("Defect Detection" in cell["html"] for cell in markdown_cells)
    assert any("fasterrcnn_resnet50_fpn" in cell["source"] for cell in code_cells)


def test_notebook_payload_never_contains_executable_markup():
    payload = _client().get("/api/v1/defect-detection/notebook").json()

    for cell in payload["cells"]:
        if cell["type"] == "markdown":
            html = cell["html"].lower()
            assert "<script" not in html
            assert "javascript:" not in html
            assert " onerror=" not in html
        for output in cell.get("outputs", []):
            if output["type"] == "image":
                assert output["mime_type"] in ("image/png", "image/jpeg")


# ─── Endpoint: raw download ──────────────────────────────────


def test_notebook_download_serves_the_original_ipynb_file():
    response = _client().get("/api/v1/defect-detection/notebook/download")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ipynb+json")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment")
    assert "defect_detection.ipynb" in disposition
    assert response.headers.get("cache-control") == "no-store"

    expected = NOTEBOOK_PATH.read_bytes()
    assert response.content == expected
    # Sanity check: what we serve is the parsed JSON the other route renders.
    assert json.loads(response.content)["nbformat"] == 4


def test_notebook_routes_report_missing_file(monkeypatch, tmp_path):
    from api import get_defect_detection_notebook as module

    monkeypatch.setattr(module, "NOTEBOOK_PATH", tmp_path / "missing.ipynb")
    client = _client()

    rendered = client.get("/api/v1/defect-detection/notebook")
    assert rendered.status_code == 503
    assert "notebook" in rendered.json()["detail"].lower()

    download = client.get("/api/v1/defect-detection/notebook/download")
    assert download.status_code == 404


# ─── Renderer: markdown sanitisation ─────────────────────────


def test_markdown_raw_html_is_escaped_not_executed():
    html = render_markdown(
        "<script>alert(1)</script>\n\n"
        "<img src=x onerror=alert(1)>\n\n"
        "![x](javascript:alert(1))"
    )

    lowered = html.lower()
    assert "<script" not in lowered
    assert "<img" not in lowered
    assert "onerror" not in lowered
    assert "javascript:" not in lowered
    # Raw HTML blocks are dropped with their contents, not passed through.
    assert "alert(1)" not in html


def test_markdown_raw_html_attributes_are_stripped():
    html = render_markdown('<b onclick="alert(1)">bold</b> <a href="javascript:x">y</a>')

    assert "<b>bold</b>" in html
    assert "onclick" not in html
    assert "javascript:" not in html
    assert "<a>y</a>" in html


def test_markdown_unsafe_link_scheme_loses_its_href():
    html = render_markdown(
        "[bad](javascript:alert(1)) and [ok](https://example.com) "
        "and [ext](//evil.example/x) and [rel](docs/readme.md)"
    )

    assert 'href="javascript:' not in html
    assert "<a>bad</a>" in html
    assert 'href="https://example.com"' in html
    assert 'rel="noopener noreferrer"' in html
    # Protocol-relative URLs are external links in disguise: no href.
    assert "<a>ext</a>" in html
    # Plain relative paths stay clickable.
    assert 'href="docs/readme.md"' in html


@pytest.mark.parametrize(
    "href",
    [
        " javascript:alert(1)",      # leading space (urlsplit pre-3.10: no scheme)
        "\tjavascript:alert(1)",
        "java\tscript:alert(1)",     # browser strips tab -> javascript:
        "java\nscript:alert(1)",
        "javascript:\x00alert(1)",
        "https://example.com/a\x7fb",
        "",
        "   ",
    ],
)
def test_is_safe_link_rejects_whitespace_and_control_chars(href):
    assert notebook_renderer._is_safe_link(href) is False


@pytest.mark.parametrize(
    "href",
    [
        "https://example.com/x",
        "http://example.com",
        "mailto:someone@example.com",
        "docs/readme.md",
        "https://example.com/a%20b",
    ],
)
def test_is_safe_link_keeps_allowed_links(href):
    assert notebook_renderer._is_safe_link(href) is True


def test_markdown_renders_basic_structure_and_keeps_code_spans_intact():
    html = render_markdown(
        "### Heading\n\n- one\n- two\n\n`a < b` and **bold**\n\n|c1|c2|\n|---|---|\n|1|2|"
    )

    assert "<h3>Heading</h3>" in html
    assert "<li>one</li>" in html
    assert "<strong>bold</strong>" in html
    # Code spans must not be double-escaped: `<` renders as text once.
    assert "<code>a &lt; b</code>" in html
    assert "&amp;lt;" not in html
    assert "<table>" in html


# ─── Renderer: outputs ───────────────────────────────────────


def test_stream_output_collapses_carriage_return_progress_and_ansi():
    cell = _code_cell(
        outputs=[
            {
                "output_type": "stream",
                "name": "stdout",
                "text": ["10%\r", "50%\r", "100%\n", "\x1b[32mdone\x1b[0m\n"],
            }
        ]
    )
    rendered = render_notebook({"cells": [cell]})

    outputs = rendered["cells"][0]["outputs"]
    assert outputs == [{"type": "text", "name": "stdout", "text": "100%\ndone"}]


def test_image_outputs_whitelist_png_and_jpeg_and_drop_svg_and_html():
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nfakepng").decode()
    jpeg = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode()
    outputs = [
        {
            "output_type": "display_data",
            "data": {
                "image/svg+xml": "<svg onload=alert(1)>",
                "text/html": "<script>alert(1)</script>",
                "image/png": [png],
                "text/plain": "<Figure>",
            },
        },
        {
            "output_type": "execute_result",
            "data": {"image/jpeg": jpeg},
            "execution_count": 3,
        },
        {
            "output_type": "display_data",
            "data": {"image/png": "not-valid-base64!!"},
        },
        {"output_type": "display_data", "data": {"application/json": {"x": 1}}},
    ]
    rendered = render_notebook({"cells": [_code_cell(outputs=outputs)]})

    cell_outputs = rendered["cells"][0]["outputs"]
    assert [o["type"] for o in cell_outputs] == ["image", "image"]
    assert cell_outputs[0]["mime_type"] == "image/png"
    assert cell_outputs[0]["data_uri"] == f"data:image/png;base64,{png}"
    assert cell_outputs[1]["mime_type"] == "image/jpeg"
    assert cell_outputs[1]["data_uri"] == f"data:image/jpeg;base64,{jpeg}"
    assert "<svg" not in json.dumps(rendered)
    assert "<script" not in json.dumps(rendered)


def test_error_output_is_returned_as_error_text():
    cell = _code_cell(
        outputs=[
            {
                "output_type": "error",
                "ename": "ValueError",
                "evalue": "bad input",
                "traceback": ["Traceback (most recent call last):", "ValueError: bad input"],
            }
        ]
    )
    rendered = render_notebook({"cells": [cell]})

    output = rendered["cells"][0]["outputs"][0]
    assert output["type"] == "error"
    assert output["ename"] == "ValueError"
    assert "ValueError: bad input" in output["text"]


def test_empty_cells_are_skipped_and_execution_count_is_kept():
    cells = [
        _markdown_cell(""),
        _code_cell(source="", outputs=[]),
        _code_cell(source="print(1)", outputs=[], execution_count=7),
        _code_cell(source="x = 2", outputs=[], execution_count=None),
    ]
    rendered = render_notebook({"cells": cells})

    assert [c["type"] for c in rendered["cells"]] == ["code", "code"]
    assert rendered["cells"][0]["execution_count"] == 7
    assert rendered["cells"][1]["execution_count"] is None


def test_outputs_and_text_are_bounded():
    long_text = "x" * (MAX_OUTPUT_TEXT_CHARS + 500)
    many_outputs = [
        {"output_type": "stream", "name": "stdout", "text": f"line {i}\n"}
        for i in range(30)
    ]
    cells = [
        _code_cell(outputs=[{"output_type": "stream", "name": "stdout", "text": long_text}]),
        _code_cell(outputs=many_outputs),
    ]
    cells += [_markdown_cell(f"## cell {i}") for i in range(MAX_CELLS)]
    rendered = render_notebook({"cells": cells})

    clipped = rendered["cells"][0]["outputs"][0]["text"]
    assert len(clipped) < len(long_text)
    assert "more chars]" in clipped
    assert len(rendered["cells"][1]["outputs"]) < len(many_outputs)
    assert rendered["summary"]["truncated"] is True
    assert len(rendered["cells"]) <= MAX_CELLS


def test_render_notebook_rejects_document_without_cells():
    with pytest.raises(NotebookError):
        render_notebook({"metadata": {}})


# ─── Renderer: loading ───────────────────────────────────────


def test_load_notebook_enforces_size_cap(monkeypatch, tmp_path):
    path = _write_notebook(tmp_path / "big.ipynb", [_markdown_cell()])
    monkeypatch.setattr(notebook_renderer, "MAX_NOTEBOOK_BYTES", 10)

    with pytest.raises(NotebookError):
        notebook_renderer.load_notebook(path)


def test_load_notebook_rejects_invalid_json(tmp_path):
    path = tmp_path / "broken.ipynb"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(NotebookError):
        notebook_renderer.load_notebook(path)


def test_notebook_payload_from_temp_notebook(tmp_path):
    path = _write_notebook(
        tmp_path / "demo.ipynb",
        [_markdown_cell("### Demo"), _code_cell(source="1 + 1")],
    )

    payload = notebook_payload(path)
    assert payload["filename"] == "demo.ipynb"
    assert payload["summary"]["cells"] == 2
    assert payload["cells"][0]["type"] == "markdown"
    assert "<h3>Demo</h3>" in payload["cells"][0]["html"]


# ─── Dashboard wiring ────────────────────────────────────────


def test_dashboard_offers_notebook_as_a_view_of_the_defect_service():
    html = _client().get("/").text

    assert 'id="nav-defect"' in html
    assert 'id="defect-panel"' in html
    # The notebook is an option inside the defect service, not a sibling entry
    # in the sidebar menu.
    assert 'id="nav-notebook"' not in html
    assert 'data-panel="notebook-panel"' not in html
    assert 'id="notebook-panel"' not in html
    assert '<p class="nav-label">notebooks</p>' not in html
    assert 'id="d-tab-notebook"' in html
    assert 'aria-controls="d-view-notebook"' in html
    assert 'id="d-view-notebook"' in html
    assert 'href="/api/v1/defect-detection/notebook/download"' in html
    assert "defect_detection.ipynb" in html

    start = html.index('id="defect-panel"')
    panel = html[start:html.index("</section>", start)]
    assert 'id="d-view-notebook"' in panel, "notebook view must live inside the defect panel"
    assert 'id="d-view-detect"' in panel

    # Roving tabindex: Tab lands on the active tab and leaves the tablist; the
    # inactive tab is reachable with the arrow keys (APG tabs, manual activation).
    detect_tag = re.search(r'<button\b[^>]*id="d-tab-detect"[^>]*>', html, flags=re.S)
    notebook_tag = re.search(r'<button\b[^>]*id="d-tab-notebook"[^>]*>', html, flags=re.S)
    assert detect_tag and 'tabindex="0"' in detect_tag.group(0)
    assert notebook_tag and 'tabindex="-1"' in notebook_tag.group(0)


def test_dashboard_js_switches_defect_views_without_a_sidebar_route():
    js = _client().get("/app.js").text

    assert "showView(" in js
    assert "nav-notebook" not in js


def test_dashboard_js_tablist_keyboard_contract():
    js = _client().get("/app.js").text

    # Arrow/Home/End move focus across the tablist; showView keeps the roving
    # tabindex on the active tab and activation stays manual (focus != click).
    assert "keydown" in js
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        assert key in js, key
    assert "tabIndex" in js
    assert "next.focus()" in js

    # A failing notebook render must not mark the view as loaded, otherwise the
    # retry button and re-opening the tab both no-op until a page reload.
    assert 0 < js.index("this._render(notebook)") < js.index("this._loaded = true")


def test_dashboard_js_fetches_the_notebook_lazily():
    js = _client().get("/app.js").text

    assert "/defect-detection/notebook" in js
    assert "class NotebookPanel" in js
    assert "panel:activated" in js
    assert "new NotebookPanel()" in js


def test_dashboard_css_styles_notebook_cells():
    css = _client().get("/styles.css").text

    for selector in (".nb-markdown", ".nb-code", ".nb-outputs", ".nb-image"):
        assert selector in css, selector

    # Tabs switch a lazily-loaded panel, so they need a visible focus ring in
    # the terminal palette (the UA default is a blue system outline).
    assert ".service-tab:focus-visible" in css
