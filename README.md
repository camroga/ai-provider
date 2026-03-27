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

## Terms of Use

This project is intended for **personal, educational, and research use only**.

- The AI models used (`vosk-model-small-es-0.42`, `deepghs/paddleocr`) are subject to their respective licenses. Vosk models are generally Apache 2.0. Review those licenses before any commercial deployment.
- Do **not** upload sensitive, private, or personally identifiable information (PII) to any publicly hosted instance of this service.
- The authors provide no warranty of accuracy for transcription or bill recognition results. Always verify critical financial data independently.

