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

> A local AI services platform exposing audio transcription and bill/invoice recognition via a FastAPI backend and a terminal-style web UI.

---

## Metadata

| Field | Value |
|---|---|
| **Project** | all-in-ai-provider |
| **Version** | 1.0.0 |
| **Language** | Python 3.10+ |
| **Framework** | FastAPI + Uvicorn |
| **AI Models** | `vosk-model-small-es-0.42`, `deepghs/paddleocr` (ONNX) |
| **UI** | Vanilla HTML / CSS / JS (terminal-style) |
| **Repository** | [github.com/camroga/ai-provider](https://github.com/camroga/ai-provider) |

---

## Requirements

- Python 3.10+
- [PyTorch](https://pytorch.org/) (with optional MPS support on Apple Silicon)
- `ffmpeg` (required for audio decoding)

Install Python dependencies:

```bash
pip install fastapi uvicorn python-multipart torch pillow vosk ffmpeg-python dghs-imgutils onnxruntime
```

---

## Download Models

Before running the server for the first time, download and cache both AI models locally.
This only needs to be done **once per environment**:

```bash
python scripts/download_models.py
```

This saves both models under `models/` in the project root:

```
models/
├── vosk-model-small-es-0.42/
└── deepghs_paddleocr/
```

> **Note:** Downloading requires an internet connection and will take a few minutes
> depending on your bandwidth. The server loads models from this local
> directory at startup — no network calls are made at runtime.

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
| `http://127.0.0.1:8000/docs` | Interactive API docs (Swagger UI) |

---

## Architecture

The project follows a **layered architecture** with a clear separation of concerns:

```
all-in-ai-provider/
├── api/
│   ├── main.py                             # App factory & Lifespan management
│   ├── get_transcript_from_audio.py        # Presentation layer — audio endpoint
│   ├── get_bill_information_from_image.py  # Presentation layer — bill endpoint
│   ├── infrastructure/
│   │   └── model_registry.py               # Infrastructure layer — Lazy-loaded models
│   └── services/
│       ├── transcript_service.py           # Domain layer — Vosk inference logic
│       └── bill_recognition_service.py     # Domain layer — PaddleOCR inference logic
├── models/                                 # Local model cache (gitignored)
├── scripts/
│   └── download_models.py              # One-time model download script
└── ui/
    ├── index.html                          # Terminal-style single-page app
    ├── styles.css
    └── app.js
```

### Layers

| Layer | Files | Responsibility |
|---|---|---|
| **Presentation** | `get_transcript_from_audio.py`, `get_bill_information_from_image.py` | HTTP routing, input validation, dependency injection |
| **Domain / Services** | `services/transcript_service.py`, `services/bill_recognition_service.py` | Pure inference logic |
| **Infrastructure** | `infrastructure/model_registry.py` | Lazy-loading models from disk; device resolution |
| **Application** | `main.py` | App factory, lifespan events, router registration, static file mounting |
| **UI** | `ui/` | Static frontend served directly by FastAPI |

### Key Design Patterns

- **Dependency Injection** — Routers receive service instances via FastAPI's `Depends`, making the system modular and testable.
- **Lazy Loading** — `ModelRegistry` (singleton) loads models on demand during initial service instantiation, minimizing memory footprint until needed.
- **Lifespan Management** — `api/main.py` uses the `lifespan` async context manager to initialize shared services (Transcript, Bill Recognition) when the server starts.

---

## Services

### 1. Audio Transcription — `audio.transcribe`

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/transcript` |
| **Accepted input** | `.wav` audio file (multipart/form-data) or **live recording** |
| **Model** | `vosk-model-small-es-0.42` |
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
| **Model** | `deepghs/paddleocr` (ONNX) |
| **Device** | CPU (ONNX optimized) |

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
| **Model** | `models/pruning/pruned_model_40.pth` — Faster R-CNN (ResNet-50 FPN), 40% pruned |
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

---

## Terms of Use

This project is intended for **personal, educational, and research use only**.

- The AI models used (`vosk-model-small-es-0.42`, `deepghs/paddleocr`) are subject to their respective licenses. Vosk models are generally Apache 2.0. Review those licenses before any commercial deployment.
- The defect detector's training and sample data is **NEU-DET** (Kechen Song & Yunhui Yan, Northeastern University). The sample links point at the public mirror `Marfbin/NEU-DET-with-yolov8`, which declares AGPL-3.0 for the repository and states no separate dataset license; the canonical NEU page states no terms of use. The images are **linked, not bundled** into this repo — clear the dataset's terms before any commercial deployment or before vendoring any of them into app assets.
- Do **not** upload sensitive, private, or personally identifiable information (PII) to any publicly hosted instance of this service.
- The authors provide no warranty of accuracy for transcription, bill recognition, or defect detection results. Always verify critical financial data independently.
