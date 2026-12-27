"""Regression tests for the dashboard static assets and navigation.

The "image.defect_scan option is missing from the UI" report had two causes:
browsers heuristically cached the old index.html / app.js because the
StaticFiles mount sent no Cache-Control, and below 700px the sidebar was
display:none with no replacement, so only the default transcript panel could
ever be reached. These tests guard both fixes without starting the app
lifespan (no models are loaded).
"""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import create_app

# NEU-DET steel strip test samples linked from the defect panel. The raw links
# are pinned to a commit (main moved before, the mirror's last push was 2023)
# and the dataset page is pinned to its trailing-slash form, which is the only
# one that answers 200 without a 301.
SAMPLE_SHA = "384ed605764f2f21e4e992c928b206717d0aa1dd"
RAW_BASE = (
    "https://raw.githubusercontent.com/Marfbin/NEU-DET-with-yolov8/"
    f"{SAMPLE_SHA}/data/NEU-DET/test/images/"
)
SAMPLES_DIR_URL = (
    "https://github.com/Marfbin/NEU-DET-with-yolov8/tree/main/data/NEU-DET/test/images"
)
DATASET_PAGE_URL = "https://faculty.neu.edu.cn/songkc/en/zdylm/263265/"
SAMPLE_FILES = (
    "crazing_281.jpg",
    "inclusion_281.jpg",
    "patches_281.jpg",
    "pitted_surface_281.jpg",
    "rolled-in_scale_281.jpg",
    "scratches_281.jpg",
)

README = Path(__file__).resolve().parents[1] / "README.md"


def _client() -> TestClient:
    # No `with` block on purpose: lifespan/startup loads the ML models.
    return TestClient(create_app())


def _defect_panel_html() -> str:
    html = _client().get("/").text
    start = html.index('id="defect-panel"')
    return html[start:html.index("</section>", start)]


def _anchors_with_href(fragment: str) -> dict[str, list[str]]:
    """Map each href in `fragment` to the attribute blobs of its <a> tags."""
    anchors: dict[str, list[str]] = {}
    for tag in re.findall(r"<a\b[^>]*>", fragment, flags=re.S):
        href = re.search(r'href="([^"]*)"', tag)
        if href:
            anchors.setdefault(href.group(1), []).append(tag)
    return anchors


def test_dashboard_assets_are_served_without_cache():
    client = _client()

    for path in ("/", "/app.js", "/styles.css"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers.get("cache-control") == "no-store", path


def test_served_dashboard_exposes_defect_scan_option():
    html = _client().get("/").text

    assert 'id="nav-defect"' in html
    assert 'id="defect-panel"' in html
    assert "pruned_model_40.pth" in html


def test_mobile_breakpoint_keeps_sidebar_navigation_visible():
    css = _client().get("/styles.css").text

    mobile_start = css.index("@media (max-width: 700px)")
    mobile_rules = css[mobile_start:]
    assert "#sidebar {" in mobile_rules

    sidebar_rule = mobile_rules.split("#sidebar {", 1)[1].split("}", 1)[0]
    assert "display: none" not in sidebar_rule


def test_defect_panel_title_names_steel_defect_detection():
    html = _client().get("/").text
    panel = re.sub(r"\s+", " ", _defect_panel_html())

    assert 'aria-label="Steel Surface Defect Detection"' in panel
    assert '<h1 class="panel-title">Steel Surface Defect Detection</h1>' in panel
    # The sidebar keeps the API method name so nav <-> panel mapping and
    # anything grepping for image.defect_scan stays intact.
    assert 'id="nav-defect"' in html
    assert 'class="nav-method">defect_scan</span>' in html
    # Data provenance is on screen, not only in the README.
    for cls in ("crazing", "inclusion", "patches", "pitted_surface",
                "rolled-in_scale", "scratches"):
        assert cls in panel, cls


def test_defect_panel_links_pinned_sample_images_without_hotlinking():
    panel = _defect_panel_html()
    anchors = _anchors_with_href(panel)

    expected = {SAMPLES_DIR_URL, DATASET_PAGE_URL} | {
        RAW_BASE + name for name in SAMPLE_FILES
    }
    # The notebook view lives inside the defect panel and links the same-origin
    # .ipynb download; it is the only other anchor allowed there.
    notebook_download = "/api/v1/defect-detection/notebook/download"
    assert set(anchors) == expected | {notebook_download}

    for href, tags in anchors.items():
        if href == notebook_download:
            for tag in tags:
                assert "download=" in tag, href
                assert 'target="_blank"' not in tag, href
            continue
        for tag in tags:
            assert 'target="_blank"' in tag, href
            rel = re.search(r'rel="([^"]*)"', tag)
            assert rel, href
            tokens = rel.group(1).split()
            assert "noopener" in tokens and "noreferrer" in tokens, href

    # Each sample URL is visible as the anchor text the user clicks.
    linked_text = dict(
        re.findall(r'<a\b[^>]*href="([^"]+)"[^>]*>([^<]*)</a>', panel, flags=re.S)
    )
    assert linked_text[SAMPLES_DIR_URL] == SAMPLES_DIR_URL
    assert linked_text[DATASET_PAGE_URL] == DATASET_PAGE_URL
    assert linked_text[DATASET_PAGE_URL].endswith("/")
    for name in SAMPLE_FILES:
        assert linked_text[RAW_BASE + name].strip() == name

    # Samples are navigation links only: never embedded or fetched at runtime.
    assert "<img" not in panel.lower()
    assert "fetch(" not in panel


def test_sample_image_urls_wrap_instead_of_overflowing_the_panel():
    css = _client().get("/styles.css").text

    # Unqualified rule (not inside the 700px breakpoint): the ~115-char raw
    # URLs overflow the 820px desktop panel too.
    assert re.search(
        r"\.zone-sub\.url-line\s*\{[^}]*overflow-wrap:\s*anywhere", css
    ), "missing overflow-wrap: anywhere rule for .zone-sub.url-line"
    mobile_start = css.index("@media (max-width: 700px)")
    assert ".zone-sub.url-line" not in css[mobile_start:]


def test_readme_documents_the_same_sample_links():
    readme = README.read_text(encoding="utf-8")

    assert SAMPLES_DIR_URL in readme
    # Trailing slash only: the no-slash form 301s to http://.
    assert DATASET_PAGE_URL in readme
    assert "263265>" not in readme

    assert SAMPLE_SHA in readme
    for name in SAMPLE_FILES:
        assert name in readme, name

    # Every raw.githubusercontent link to the mirror in the README must be
    # pinned to the SHA, never to the moving `main` branch.
    refs = re.findall(
        r"raw\.githubusercontent\.com/Marfbin/NEU-DET-with-yolov8/([^/`\s]+)/", readme
    )
    assert refs, "README no longer documents the direct sample URLs"
    assert set(refs) == {SAMPLE_SHA}, refs
