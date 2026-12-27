---
title: AI Provider
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
short_description: AI transcription, invoice recognition and defect detection
---

# all-in-ai-provider

> A local AI services platform exposing audio transcription, bill/invoice recognition and steel-surface defect detection via a FastAPI backend and a terminal-style web UI.

---

## Metadata

| Field | Value |
|---|---|
| **Project** | all-in-ai-provider |
| **Version** | 1.0.0 |
| **Language** | Python 3.10+ |
| **Framework** | FastAPI + Uvicorn |
| **AI Models** | `vosk-model-small-es-0.42`, `deepghs/paddleocr` (ONNX), pruned Faster R-CNN (ResNet-50 FPN) on NEU-DET |
| **UI** | Vanilla HTML / CSS / JS (terminal-style) |
| **Repository** | [github.com/camroga/ai-provider](https://github.com/camroga/ai-provider) |

---

## Requirements

- Python 3.10+
- [PyTorch](https://pytorch.org/) (the defect detector runs on CUDA when available, otherwise CPU — MPS is not used)
- `ffmpeg` (required for audio decoding)

Install Python dependencies:

```bash
pip install fastapi uvicorn python-multipart torch pillow vosk ffmpeg-python dghs-imgutils onnxruntime
```

---

## Download Models

The API serves three models; the setup script downloads **two of the three**. Before running the server for the first time:

```bash
pip install -r requirements.txt        # transformers/accelerate pull in huggingface_hub for the snapshot download
python scripts/download_models.py      # Vosk + PaddleOCR snapshot
git lfs pull models/pruning/pruned_model_40.pth   # detector — shipped via git-lfs, not downloaded by the script
```

This only needs to be done **once per environment**. After both steps `models/` looks like:

```
models/
├── vosk-model-small-es-0.42/                 # unzipped from alphacephei (gitignored)
├── hub/models--deepghs--paddleocr/…          # HF cache written by download_models.py; only
│                                             # det/ch_PP-OCRv4_det and rec/ch_PP-OCRv4_rec are loaded
├── xet/                                      # HF transfer cache
└── pruning/pruned_model_40.pth               # git-lfs (158 MB, sha256 3e8fbaf2…95467e)
```

The detector checkpoint is tracked in-repo with LFS, so `git lfs pull` is all it needs; `GET /api/v1/health` reports `pruned_model_40.pth is a git-lfs pointer, run git lfs pull` if it was skipped.

> **Offline note.** `api/main.py` sets `HF_HOME` to `models/` at import, before `imgutils` is imported, so `uvicorn api.main:app` makes no runtime network calls. That guarantee is scoped to the `api.main` entrypoint — a script or test that touches OCR without importing `api.main` first resolves the HF cache at `~/.cache/huggingface` and reaches the network. Vosk and the detector load in the lifespan; OCR weights load lazily on the first `/api/v1/bill` request.

---

## Model References

Every model the API serves, with its upstream source:

| Service | Local artifact | Upstream / reference | License |
|---|---|---|---|
| Audio transcription | `models/vosk-model-small-es-0.42` (gitignored) | [Vosk model list](https://alphacephei.com/vosk/models) · [direct download](https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip) · [vosk-api](https://github.com/alphacep/vosk-api) | Apache 2.0 (per model list) |
| Bill / invoice OCR | `models/hub/models--deepghs--paddleocr/…` (HF cache, gitignored; snapshot revision as of this writing `e7bd63d9…` — the script does not pin it). Only `det/ch_PP-OCRv4_det` + `rec/ch_PP-OCRv4_rec` are loaded | [deepghs/paddleocr](https://huggingface.co/deepghs/paddleocr) · [PaddleOCR upstream](https://github.com/PaddlePaddle/PaddleOCR) · [imgutils OCR docs](https://dghs-imgutils.deepghs.org/main/api_doc/ocr/index.html) | Apache-2.0 (PaddleOCR); HF mirror under [RDLicense](https://huggingface.co/spaces/deepghs/RDLicence), which defers to the original license |
| Steel surface defects | `models/pruning/pruned_model_40.pth` (tracked, git-lfs) | [torchvision 0.28 Faster R-CNN ResNet-50 FPN](https://pytorch.org/vision/0.28/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) · dataset: [NEU-DET (Song & Yan)](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/) · paper: [10.1016/j.apsusc.2013.09.002](https://doi.org/10.1016/j.apsusc.2013.09.002) · [public mirror](https://github.com/Marfbin/NEU-DET-with-yolov8/tree/main/data/NEU-DET/test/images) · provenance in-repo: [`defect_detection.ipynb`](models/pruning/defect_detection.ipynb), [`pruned_model_40.json`](models/pruning/pruned_model_40.json) | code & COCO-initialised weights BSD-3-Clause (pytorch/vision); checkpoint fine-tuned on NEU-DET, whose terms are unresolved (see Terms of Use) |

**Detector numbers** (from `models/pruning/pruned_model_40.json`, NEU-DET reserved test split — 15 %, never used for model selection): the shipped pruned checkpoint scores **mAP 0.3597 / mAP@50 0.7359 / mAP@75 0.3181** (notebook cell 89), i.e. ~97.7 % of the 0.3682 mAP pre-pruning baseline (0.3682 / 0.7308 / 0.3295, cell 66). Pruning is unstructured and stored densely (`sparse_storage: false`), so there is **no size, memory or latency gain** — the "40 % pruned" label is about parameter sparsity, not runtime speed.

> Other folders under `models/` (`whisper-*`, `wav2vec2-large-xlsr-53`,
> `donut-base-finetuned-docvqa`, `PP-OCRv3_mobile_*`, `logistic_regression`,
> `quantization_multiclass_classification`, `analise_metrics`, and the stale
> `deepghs_paddleocr/` duplicate) are notebook / experiment artifacts and are
> **not** loaded by the API.

---

## What Each Service Does

One line each; details in [Services](#services) below.

- **`audio.transcribe`** (`POST /api/v1/transcript`) — Takes a `.wav` upload or browser-recorded PCM, normalises it with `ffmpeg` to 16 kHz mono 16-bit PCM through pipes, and decodes it with Vosk (`vosk-model-small-es-0.42`, Spanish). Returns `{"filename", "transcript"}`. Nothing is stored.
- **`image.bill_scan`** (`POST /api/v1/bill`) — Takes a photo of a bill/invoice, opens it as RGB, runs PaddleOCR ONNX detection + recognition (`ch_PP-OCRv4_det` / `ch_PP-OCRv4_rec`) via `imgutils.ocr`, then applies regex heuristics over the recognised lines to pull **Total Amount**, **Date** and **Vendor** (`NIF`/`NIT`). Returns `{entities, full_text}`. This is OCR + heuristics, not a trained extraction model — fields can be `Not found`. Weights load on the first request.
- **`image.defect_scan`** (`POST /api/v1/defect-detection`) — Takes a steel-surface image, runs a 40 %-pruned torchvision Faster R-CNN (ResNet-50 FPN) fine-tuned on NEU-DET, filters boxes by `DEFECT_SCORE_THRESHOLD`, and returns the top class, confidence and boxes `[xmin, ymin, xmax, ymax]`. CUDA or CPU only (no MPS). `no_defect` means "nothing above threshold", not "clean surface".
  - *`notebook` tab of the same panel* (`GET /api/v1/defect-detection/notebook`) — Serves a sanitised, render-ready view of the training notebook behind that model (`models/pruning/defect_detection.ipynb`) with recorded outputs embedded (PNG/JPEG figures as data URIs), plus a `model` block with the served checkpoint's held-out metrics from `models/pruning/pruned_model_40.json`. Typed contract (`NotebookResponse`) so `/docs` publishes the JSON shape. `GET /api/v1/defect-detection/notebook/download` returns the original `.ipynb`. Read-only, no model dependency.

---

## How to Run the Server

From the project root directory:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

The server starts at **http://127.0.0.1:8000**.

| Path | Description |
|---|---|
| `http://127.0.0.1:8000/` | Web UI dashboard |
| `http://127.0.0.1:8000/api/v1/health` | Health check |
| `http://127.0.0.1:8000/api/v1/defect-detection/notebook` | Rendered defect training notebook (JSON for the dashboard) |
| `http://127.0.0.1:8000/api/v1/defect-detection/notebook/download` | Original `defect_detection.ipynb` download |
| `http://127.0.0.1:8000/docs` | Interactive API docs (Swagger UI) |

---

## Architecture

The project follows a **layered architecture** with a clear separation of concerns:

```
all-in-ai-provider/
├── api/
│   ├── main.py                              # App factory, lifespan, body-limit middleware, /health
│   ├── get_transcript_from_audio.py         # Presentation layer — audio endpoint
│   ├── get_bill_information_from_image.py   # Presentation layer — bill endpoint
│   ├── get_defect_detection_image.py        # Presentation layer — defect endpoint + InferenceGate
│   ├── get_defect_detection_notebook.py     # Presentation layer — notebook render / download endpoints
│   ├── infrastructure/
│   │   ├── model_registry.py                # Infrastructure layer — lazy-loaded models
│   │   ├── defect_detector.py               # Infrastructure layer — Faster R-CNN container / checkpoint loader
│   │   └── notebook_renderer.py             # Infrastructure layer — sanitised .ipynb → UI payload
│   └── services/
│       ├── transcript_service.py            # Domain layer — Vosk inference logic
│       ├── bill_recognition_service.py      # Domain layer — PaddleOCR + regex heuristics
│       └── defect_detection_service.py      # Domain layer — Faster R-CNN inference logic
├── models/                                  # Local model cache (vosk/OCR gitignored; detector via git-lfs)
├── scripts/
│   └── download_models.py                   # One-time download of Vosk + PaddleOCR snapshot
└── ui/
    ├── index.html                           # Terminal-style single-page app
    ├── styles.css
    └── app.js
```

### Layers

| Layer | Files | Responsibility |
|---|---|---|
| **Presentation** | `get_transcript_from_audio.py`, `get_bill_information_from_image.py`, `get_defect_detection_image.py`, `get_defect_detection_notebook.py` | HTTP routing, input validation, dependency injection, upload admission control |
| **Domain / Services** | `services/transcript_service.py`, `services/bill_recognition_service.py`, `services/defect_detection_service.py` | Pure inference logic |
| **Infrastructure** | `infrastructure/model_registry.py`, `infrastructure/defect_detector.py`, `infrastructure/notebook_renderer.py` | Lazy-loading models from disk; device resolution; checkpoint loader; notebook → sanitised payload |
| **Application** | `main.py` | App factory, lifespan events, router registration, body-size middleware, static file mounting |
| **UI** | `ui/` | Static frontend served directly by FastAPI |

### Key Design Patterns

- **Dependency Injection** — Routers receive service instances via FastAPI's `Depends`, making the system modular and testable.
- **Lazy Loading** — `ModelRegistry` (singleton) loads models on demand: Vosk and the detector are built during lifespan startup, the OCR `imgutils.ocr` function itself is bound lazily and its ONNX weights are fetched from the local HF cache on the first `/api/v1/bill` request.
- **Lifespan Management** — `api/main.py` uses the `lifespan` async context manager to initialise the shared services; a detector load failure is recorded and surfaced via `/api/v1/health` (`503` on the route) instead of aborting startup.
- **Admission control** — `InferenceGate` bounds concurrent defect-detector forward passes on the event loop and fails fast with `503` + `Retry-After` rather than starving `/api/v1/health`.

---

## Services

### 1. Audio Transcription — `audio.transcribe`

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/transcript` |
| **Accepted input** | `.wav` audio file (multipart/form-data) or **live recording** |
| **Model** | [`vosk-model-small-es-0.42`](https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip) ([Vosk](https://alphacephei.com/vosk/models), [vosk-api](https://github.com/alphacep/vosk-api)) |
| **Device** | CPU (Vosk optimized) |

**Request (curl):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/transcript \
  -F "audio=@your_file.wav"
```

**Response:**
```json
{
  "filename": "recorded_audio_123456789.wav",
  "transcript": "Transcribed text appears here."
}
```

**How it works:** The dashboard allows you to either drop a pre-recorded `.wav` file or record audio directly from your microphone. Recorded audio is captured in real-time as a PCM stream, encoded to a `.wav` file, and sent to the Vosk backend for inference. The backend normalizes the audio using `ffmpeg` before decoding speech tokens.


---

### 2. Bill / Invoice Recognition — `image.bill_scan`

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/bill` |
| **Accepted input** | `.jpg`, `.jpeg`, `.png`, `.webp`, `.tiff` (image/multipart) |
| **Model** | [`deepghs/paddleocr`](https://huggingface.co/deepghs/paddleocr) — `ch_PP-OCRv4_det` + `ch_PP-OCRv4_rec` (ONNX via [`imgutils.ocr`](https://dghs-imgutils.deepghs.org/main/api_doc/ocr/index.html); upstream [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) |
| **Device** | CPU (ONNX optimized) |
| **Weight load** | Lazy — the ONNX weights are loaded from the local HF cache on the first request (not in the lifespan) |

**How it works:** The image is opened as RGB and passed to `imgutils.ocr()` (`ocr(image)`), which runs the PaddleOCR ONNX detection model to find text lines and the recognition model to read them, returning `(bbox, text, confidence)` tuples. All recognised lines are joined into `full_text`; regex heuristics then extract `Total Amount` (a decimal amount after the word "Total"), `Date` (`dd/mm/yy`, `dd/mm/yyyy` or `yyyy-mm-dd`) and `Vendor` (the token after `NIF`/`NIT`). Anything not matched is returned as `"Not found"` — this is heuristics on OCR text, not a trained field-extraction model.

**Request (curl):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/bill \
  -F "image=@invoice.jpg"
```

**Response:**
```json
{
  "filename": "invoice.jpg",
  "bill_information": {
    "entities": {
      "Total Amount": "42.00",
      "Date": "2024-03-01",
      "Vendor": "Acme Corp"
    },
    "full_text": "Acme Corp\nDate: 2024-03-01\nTotal: 42.00\n..."
  }
}
```

---

### 3. Steel Surface Defect Detection — `image.defect_scan`

The dashboard panel is titled **Steel Surface Defect Detection**; the sidebar entry stays `image.defect_scan`.

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/defect-detection` |
| **Accepted input** | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.tif` (image/multipart) |
| **Domain** | Hot-rolled steel strip surfaces — **NEU-DET** (Song & Yan, Northeastern University), 200 × 200 images, 6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`. Images of other materials (tile, PCB, paper) are out of domain and their labels mean nothing here |
| **Model** | `models/pruning/pruned_model_40.pth` — [Faster R-CNN (ResNet-50 FPN), torchvision 0.28](https://pytorch.org/vision/0.28/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html), 40% unstructured pruning (`sparse_storage: false`). Provenance: [`defect_detection.ipynb`](models/pruning/defect_detection.ipynb), [`pruned_model_40.json`](models/pruning/pruned_model_40.json) |
| **Test metrics** | Shipped pruned checkpoint on the reserved 15% NEU-DET test split: **mAP 0.3597 / mAP@50 0.7359 / mAP@75 0.3181** (baseline `best_model.pth`: 0.3682 / 0.7308 / 0.3295) |
| **Device** | CUDA when available, otherwise CPU (MPS is not supported by `torchvision::nms`) |
| **Score threshold** | `DEFECT_SCORE_THRESHOLD` env var (default `0.5`); reported back as `detection_threshold` |
| **Limits** | 10 MB upload, 4096 × 4096 px; oversize returns `413`. App-wide `MAX_REQUEST_BODY_BYTES` (default 11 MB = 10 MB file + multipart overhead) is enforced by `RequestBodyLimitMiddleware` before multipart parsing, covering every route (including bill/transcript) for both declared `Content-Length` and chunked uploads |
| **Worker** | Run with a single uvicorn worker — three models share one process and CPU inference is the bottleneck |
| **Load error** | Surfaced by `GET /api/v1/health` under `services.defect_detection` (e.g. a git-lfs pointer file reports `pruned_model_40.pth is a git-lfs pointer, run git lfs pull`) |

**Request (curl):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/defect-detection \
  -F "image=@surface.jpg"
```

**Response:**
```json
{
  "filename": "surface.jpg",
  "defect_detection": {
    "defect_type": "scratches",
    "confidence": 0.9389,
    "detection_threshold": 0.5,
    "detections": [
      {
        "defect_type": "scratches",
        "confidence": 0.9389,
        "box": [12.5, 40.0, 181.2, 65.3]
      }
    ]
  }
}
```

`defect_type` is the highest-confidence class among `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`, or `no_defect` when nothing passes the active confidence threshold (`DEFECT_SCORE_THRESHOLD`, default `0.5`, echoed as `detection_threshold`). `box` coordinates are `[xmin, ymin, xmax, ymax]` in image pixels of the EXIF-transposed image (the same orientation a browser renders), so overlays scale by `naturalWidth` / `naturalHeight` directly. Errors: `400` unsupported extension or undecodable image, `413` upload over 10 MB or image over 4096 × 4096 px, `503` detector not loaded, `503` + `Retry-After: 1` when the detector is busy (no inference slot freed within `DEFECT_INFERENCE_MAX_WAIT_SECONDS`, default `5` s), `500` unexpected. Only one inference runs at a time; requests waiting for the slot hold no worker thread, so a burst cannot stall `/api/v1/health`.

**How it works:** The `image.defect_scan` dashboard panel sends the uploaded image as raw bytes (no client-side resize or normalization) to the endpoint and displays the headline defect class and confidence, any additional classes detected, and the full list of boxes. The active confidence threshold is shown when the API returns `detection_threshold`. Because the detector has never been trained on defect-free surfaces, `no_defect` is rendered as "no region scored above threshold" with a caveat — it is **not** a clean-surface verdict.

**Sample images (trying it out):** the panel's `#d-sample-images` block lists six NEU-DET test images so a tester has in-domain input without hunting for data:

- directory (browse entry point, `main`): <https://github.com/Marfbin/NEU-DET-with-yolov8/tree/main/data/NEU-DET/test/images>
- direct JPEGs, pinned to commit `384ed605764f2f21e4e992c928b206717d0aa1dd`: `https://raw.githubusercontent.com/Marfbin/NEU-DET-with-yolov8/384ed605764f2f21e4e992c928b206717d0aa1dd/data/NEU-DET/test/images/<class>_281.jpg` for `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`
- dataset page (Song & Yan, NEU): <https://faculty.neu.edu.cn/songkc/en/zdylm/263265/> — note the **trailing slash**; the no-slash form answers `301` to `http://…/263265/`

These are plain `<a href>` navigation links: the app never fetches or embeds the images at runtime (no `<img>`, no `fetch`), so there is no third-party uptime dependency on the page. Raw links are SHA-pinned because the mirror's last push is 2023-12-07 and `main` can move; the directory link stays on `main`. The mirror stores the set as 3-channel RGB JPEG rather than the original grayscale — harmless, since the service does `exif_transpose(...).convert("RGB")` anyway.

All six were run through the shipped checkpoint (threshold 0.5, CPU, ~0.75–0.92 s per image); each returns its filename class as top-1:

| Sample | Primary detection | Top-1 score |
|---|---|---|
| `crazing_281.jpg` | `crazing` | 0.9145 |
| `inclusion_281.jpg` | `inclusion` | 0.9646 |
| `patches_281.jpg` | `patches` | 0.9789 |
| `pitted_surface_281.jpg` | `pitted_surface` | 0.9766 |
| `rolled-in_scale_281.jpg` | `rolled-in_scale` | 0.9648 |
| `scratches_281.jpg` | `scratches` | 0.9617 |

`pitted_surface_281.jpg` also yields a second above-threshold detection, `inclusion` @ 0.6982 — this is correct, not noise: the ground-truth label file at the pinned commit has two boxes for that image (`pitted_surface` and `inclusion`). So do not read the samples as "one image = one class"; the panel's additional-detections list showing two classes there is expected. The other five return a single class. No defect-free sample is offered: the detector has no clean-surface class (see the `no_defect` caveat above), so a "clean" sample would demo noise rather than accuracy.

**Health:** `GET /api/v1/health` always returns `200` while the API process is up (the dashboard footer reads it as `api: connected`) and reports per-service readiness:

```json
{
  "status": "healthy",
  "service": "AI Provider API",
  "services": {
    "defect_detection": {"status": "ready", "reason": null}
  }
}
```

If the detector failed to load, `status` stays `200`/`healthy` but `defect_detection` becomes `{"status": "unavailable", "reason": "<one-line cause>"}` (repo-relative paths, no traceback), which explains the `503` returned by the defect route without reading the server log.

**Development:** `pip install -r requirements-dev.txt` (adds `pytest` + `httpx`; `torch==2.13.0` / `torchvision==0.28.0` are pinned because the detector reloads torchvision's Faster R-CNN graph `strict=True` against the 295-key checkpoint), then `pytest tests -q`.

#### Notebook tab — `GET /api/v1/defect-detection/notebook`

The `notebook` tab of the `image.defect_scan` panel shows the notebook behind the served model — `models/pruning/defect_detection.ipynb` (dataset → Faster R-CNN → pruning → `pruned_model_40.pth` → API) rendered with the outputs recorded during the training run. It is a view of the defect service, not a separate service in the sidebar menu.

| Property | Value |
|---|---|
| **Rendered endpoint** | `GET /api/v1/defect-detection/notebook` — JSON payload for the dashboard (`Cache-Control: no-store`) |
| **Download endpoint** | `GET /api/v1/defect-detection/notebook/download` — the original `.ipynb` (`application/x-ipynb+json`, `Content-Disposition: attachment`) |
| **Source** | `models/pruning/defect_detection.ipynb` — fixed path, no user input reaches the filesystem |
| **Rendering** | Markdown cells via Python-Markdown (`api/infrastructure/notebook_renderer.py`) through a tag allow-list sanitizer: raw HTML is dropped, links keep only http/https/mailto hrefs or relative paths (protocol-relative `//host` links lose their href; hrefs are stripped and rejected if any control character remains); code cells keep source + outputs; `image/png` / `image/jpeg` outputs are embedded as data URIs after base64 validation; SVG, HTML and widget outputs are dropped |
| **Caps** | Notebook 8 MB, 400 cells, 12 outputs per cell, 4000 chars per text output |
| **Errors** | `503` when the notebook is missing, unreadable or oversized, or when the `model` sidecar (`models/pruning/pruned_model_40.json`) is missing or invalid (`detail` names the reason); `404` on download when missing. Independent of the detector lifespan, so the notebook stays readable when `POST /api/v1/defect-detection` returns `503` |
| **Payload** | `{filename, format, language, model, summary, cells[]}` — `model` = `{artifact, pruning:{ratio, sparse_storage}, test_metrics:{dataset, split, shipped_pruned:{map, map_50, map_75}, baseline_best_model:{map, map_50}}}`; an empty `cells` list renders the panel's empty state |

The notebook is **a view of the defect service, not a sidebar entry**: open `image.defect_scan` and switch the service tab between `detect` (run the served model) and `notebook` (how it was trained and pruned). The notebook view is lazy-loaded on first open (~1 MB of cells + figures) and keeps its rendered cells when you switch back and forth. `markdown` (Python-Markdown) is the only dependency this feature adds.

Above the cells the panel shows a **served model** strip built from the payload's `model` block — the same numbers as the Detector numbers paragraph above: `pruned_model_40.pth`, 40 % unstructured pruning (`sparse_storage: false`, no size/latency gain), NEU-DET reserved test split, **mAP 0.3597 · mAP@50 0.7359** (baseline 0.3682) — with a caption stating that the cells below are the training log and intermediate validation figures (such as cell 76's 0.4014 at 10 % pruning) are not the served checkpoint. The `model` block is read from `models/pruning/pruned_model_40.json` at request time, so the header cannot be edited out of sync with the notebook; if the sidecar is missing or invalid the route returns `503` (the panel shows its error state + retry) rather than rendering the notebook with no authoritative numbers. The endpoint's `response_model` is `NotebookResponse` (`api/infrastructure/notebook_renderer.py`), which documents the JSON shape in `/docs` and rejects a payload that drifts from it. The panel aborts the notebook fetch after 15 s and lands in the error state instead of a stuck loading screen.

---

## Terms of Use

This project is intended for **personal, educational, and research use only**.

- The AI models used are subject to their respective licenses: `vosk-model-small-es-0.42` is Apache 2.0; the `deepghs/paddleocr` ONNX mirror is distributed under RDLicense, which defers to PaddleOCR's own Apache-2.0 license. Review them before any commercial deployment.
- The defect detector's **code and COCO-initialised weights** come from `pytorch/vision` (BSD-3-Clause). The fine-tuned checkpoint (`pruned_model_40.pth`) derives from **NEU-DET** (Kechen Song & Yunhui Yan, Northeastern University), whose terms are unresolved — treat redistribution of the checkpoint the same way as redistribution of the dataset.
- The defect detector's training and sample data is **NEU-DET** (Kechen Song & Yunhui Yan, Northeastern University). The sample links point at the public mirror `Marfbin/NEU-DET-with-yolov8`, which declares AGPL-3.0 for the repository and states no separate dataset license; the canonical NEU page states no terms of use. The images are **linked, not bundled** into this repo — clear the dataset's terms before any commercial deployment or before vendoring any of them into app assets.
- Do **not** upload sensitive, private, or personally identifiable information (PII) to any publicly hosted instance of this service.
- The authors provide no warranty of accuracy for transcription, bill recognition, or defect detection results. Always verify critical financial data independently.
