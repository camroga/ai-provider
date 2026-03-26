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
| **AI Models** | `vosk-model-small-es-0.42`, `naver-clova-ix/donut-base-finetuned-docvqa` |
| **UI** | Vanilla HTML / CSS / JS (terminal-style) |
| **Repository** | [github.com/camroga/ai-provider](https://github.com/camroga/ai-provider) |

---

## Requirements

- Python 3.10+
- [PyTorch](https://pytorch.org/) (with optional MPS support on Apple Silicon)
- `ffmpeg` (required by Whisper for audio decoding)

Install Python dependencies:

```bash
pip install fastapi uvicorn python-multipart transformers torch pillow vosk ffmpeg-python
```

Install ffmpeg (macOS):

```bash
brew install ffmpeg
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
└── donut-base-finetuned-docvqa/
```

> **Note:** Downloading requires an internet connection and will take a few minutes
> depending on your bandwidth (~3 GB total). The server loads models from this local
> directory at startup — no network calls are made at runtime.

---

## How to Run the Server

From the project root directory:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8081
```

The server starts at **http://127.0.0.1:8081**.

| Path | Description |
|---|---|
| `http://127.0.0.1:8081/` | Web UI dashboard |
| `http://127.0.0.1:8081/api/v1/health` | Health check |
| `http://127.0.0.1:8081/docs` | Interactive API docs (Swagger UI) |

---

## Architecture

The project follows a **layered architecture** with a clear separation of concerns:

```
all-in-ai-provider/
├── api/
│   ├── main.py                             # App factory — wires routers & mounts UI
│   ├── get_transcript_from_audio.py        # Presentation layer — audio endpoint
│   ├── get_bill_information_from_image.py  # Presentation layer — bill endpoint
│   ├── infrastructure/
│   │   └── model_registry.py               # Infrastructure layer — model loading & DI
│   └── services/
│       ├── transcript_service.py           # Domain layer — Vosk inference logic
│       └── bill_recognition_service.py     # Domain layer — Donut inference logic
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
| **Domain / Services** | `services/transcript_service.py`, `services/bill_recognition_service.py` | Pure inference logic — no model loading |
| **Infrastructure** | `infrastructure/model_registry.py` | Load models from disk at startup; expose to DI layer |
| **Application** | `main.py` | App factory, startup event, router registration, static file mounting |
| **UI** | `ui/` | Static frontend served directly by FastAPI |

### Key Design Patterns

- **Protocol-based interfaces** — Each router defines a `Protocol` (e.g. `IAudioTranscriptService`) so the service implementation is injected via FastAPI's `Depends`, making it easy to swap or mock.
- **Singleton model registry** — `ModelRegistry` is initialized once at startup via `@app.on_event("startup")` and holds all loaded models. Services receive models via constructor injection — zero loading at request time.
- **Application factory** — `create_app()` in `main.py` builds and configures the `FastAPI` instance, keeping setup testable and separated from execution.

---

## Services

### 1. Audio Transcription — `audio.transcribe`

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/transcript` |
| **Accepted input** | `.wav` audio file (multipart/form-data) |
| **Model** | `vosk-model-small-es-0.42` |
| **Device** | CPU (Vosk optimized) |

**Request (curl):**
```bash
curl -X POST http://127.0.0.1:8081/api/v1/transcript \
  -F "audio=@your_file.wav"
```

**Response:**
```json
{
  "filename": "your_file.wav",
  "transcript": "Transcribed text appears here."
}
```

**How it works:** The uploaded audio bytes are written to a temporary `.wav` file, normalized to 16kHz mono PCM using `ffmpeg`, and passed to the Vosk `KaldiRecognizer`. The temporary file is deleted after inference.

---

### 2. Bill / Invoice Recognition — `image.bill_scan`

| Property | Value |
|---|---|
| **Endpoint** | `POST /api/v1/bill` |
| **Accepted input** | `.jpg`, `.jpeg`, `.png`, `.webp`, `.tiff` image (multipart/form-data) |
| **Model** | `naver-clova-ix/donut-base-finetuned-docvqa` |
| **Device** | MPS (Apple Silicon) or CPU |

**Request (curl):**
```bash
curl -X POST http://127.0.0.1:8081/api/v1/bill \
  -F "image=@invoice.jpg"
```

**Response:**
```json
{
  "filename": "invoice.jpg",
  "bill_information": {
    "entities": {
      "What is the total amount?": "€42.00",
      "What is the date?": "2024-03-01",
      "What is the vendor name?": "Acme Corp",
      "What is the invoice number?": "INV-0042",
      "What is the tax amount?": "€7.00"
    }
  }
}
```

**How it works:** The image is decoded and passed through the Donut DocVQA model one question at a time. A set of five predefined questions extracts the most relevant invoice fields. Results are returned as a structured dictionary.

---

## Terms of Use

This project is intended for **personal, educational, and research use only**.

- The AI models used (`vosk-model-small-es-0.42`, `naver-clova-ix/donut-base-finetuned-docvqa`) are subject to their respective licences. Vosk models are generally Apache 2.0. Review those licences before any commercial deployment.
- Do **not** upload sensitive, private, or personally identifiable information (PII) to any publicly hosted instance of this service.
- The authors provide no warranty of accuracy for transcription or bill recognition results. Always verify critical financial data independently.
- Redistribution or commercial use of this software requires explicit permission from the project owner.
