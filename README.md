# NeuroAlign

**NeuroAlign** is a multimodal affective-computing engine that aligns Large Language Model (LLM) responses with the user's real-time emotional state. It combines **keystroke dynamics** (CNN-LSTM), **facial expression recognition** (DeepFace) and **text sentiment** (Google Gemini) into a single valence/arousal estimate. That estimate then changes the LLM's system prompt (tone), temperature and memory depth, so replies become more fitting, empathetic and responsive.

---

## Features

| Area | What it does |
|---|---|
| **Keystroke dynamics** | A PyTorch **CNN-LSTM** with attention classifies typing rhythm (dwell time, digraph latencies) into 4 states: `positive`, `angry`, `sad`, `neutral`. A **rolling per-user baseline** keeps learning the user's normal typing speed so it can spot changes from it. |
| **Facial expression** | **DeepFace** (FER CNN) runs on webcam frames taken in the browser, with **CLAHE** lighting normalisation. The 7 DeepFace emotions are mapped into valence/arousal. Optional: turn it off with `FACIAL_ENABLED=false`. |
| **Text sentiment** | **Gemini** returns JSON with the emotion and its valence/arousal. If there is no API key, or a call fails, a keyword classifier is used instead. |
| **Fusion** | **Dynamic confidence weighting:** each signal's weight depends on its own data quality, and weak signals are dropped. **Dual-scale EMA smoothing** blends a fast per-message scale with a slow per-session scale. The result is one of five zones: `positive_high`, `positive_low`, `neutral`, `negative_high`, `negative_low`. |
| **LLM adaptation** | Each zone has its own tone instructions, temperature and conversation-memory depth. |
| **Multi-user sessions** | Each browser tab gets its own isolated fusion state, chat history and typing baseline. Sessions expire after a TTL and are capped using LRU eviction. |

## Architecture

```
Browser (frontend/)                      FastAPI backend (backend/)
────────────────────                     ─────────────────────────────────────────
keydown/keyup timings ─┐                 text_analyzer ──► llm_client (Gemini / fallback)
webcam frames (JPEG) ──┼─► POST /api/chat ─► keystroke_engine (CNN-LSTM)
message text ──────────┘   X-Session-ID  ─► facial_engine (DeepFace)
                                           │
                                           ▼
                                  sessions ─► fusion (per session) ─► llm_adapter ─► Gemini
                                           │
◄──────────── response + emotional state + signals + adaptation ◄──┘
```

## Quick start

### 1. Prerequisites
* Python **3.10 – 3.12** (tested on 3.12)
* ~2 GB of disk space (mostly PyTorch)
* A webcam (optional) and a [Gemini API key](https://aistudio.google.com/apikey) (optional; without one the app runs in offline mode)

### 2. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate

# CPU-only PyTorch (much smaller download); skip this line if you want CUDA
pip install --index-url https://download.pytorch.org/whl/cpu torch

pip install -r requirements.txt
```

### 3. Configure
```bash
cp .env.example .env      # then edit .env and set GEMINI_API_KEY
```

### 4. Run
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
# for development: uvicorn main:app --reload
```
On the first launch DeepFace downloads its emotion weights (~6 MB) into `~/.deepface`.

### 5. Open the UI
Go to **http://localhost:8000**. Optionally turn on the camera, then type a message and watch the emotional state and the LLM adaptation change.

### Docker
```bash
docker build -t neuroalign .
docker run -p 8000:8000 --env-file .env neuroalign
```

## Configuration

Every setting is an environment variable (or a line in `.env`). See [`.env.example`](.env.example).

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Gemini key. If empty, the app uses offline keyword classification and canned replies. |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Model used for classification and chat. |
| `GEMINI_TIMEOUT_MS` | `30000` | Timeout for each Gemini request. |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Bind address (used by `python main.py`). |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `CORS_ORIGINS` | *(empty)* | Comma-separated origins allowed to call the API. If empty, only same-origin requests work. |
| `FACIAL_ENABLED` | `true` | Set to `false` to skip loading DeepFace (faster startup, less memory). |
| `MAX_MESSAGE_CHARS` | `4000` | Longest chat message accepted. |
| `MAX_KEYSTROKE_EVENTS` | `2000` | Most keystroke events accepted per request. |
| `MAX_FACIAL_FRAMES` / `MAX_FRAME_BYTES` | `8` / `500000` | Limits on webcam frames. |
| `SESSION_TTL_SECONDS` / `MAX_SESSIONS` | `3600` / `1000` | Session expiry time and the most sessions kept at once. |

## API

Interactive docs are at **`/docs`** (Swagger UI). Sessions are chosen with the `X-Session-ID` header or a `session_id` field in the body (8–64 characters, `[A-Za-z0-9_-]`).

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | `{message, keystroke_events[], facial_frames[], session_id?}`. Returns the reply, fused emotional state, per-signal results and adaptation parameters. |
| `POST` | `/api/telemetry/keystrokes` | `{events[], session_id?}`. Updates the rolling typing baseline without calling the LLM. |
| `GET` | `/api/status` | The current emotional state and the last 10 fusion results for the session. |
| `POST` | `/api/reset` | Clears the session's emotional state, chat history and typing baseline. |
| `GET` | `/api/health` | Liveness check, plus the status of each part (keystroke model, facial model, Gemini). |

A keystroke event looks like `{"keyCode": 65, "keyDown": 0.000, "keyUp": 0.092}`. Times are in **seconds**.

## Optional: desktop keystroke tracker

`global_tracker.py` streams keystroke *timings* from every application to the backend while it is switched on. This helps the typing baseline learn faster.

```bash
pip install -r requirements-tracker.txt
python global_tracker.py --url http://localhost:8000 --session <your-session-id>
```
To find the browser's session id, hover over the connection pill in the UI header. You can also fix the id yourself by opening `http://localhost:8000/?session=<id>`.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```
The test suite runs fully offline: Gemini and DeepFace are turned off. It covers fusion, keystroke inference and input cleaning, text classification and parsing, sessions, and every API endpoint, including input validation. CI runs it on each push (`.github/workflows/ci.yml`).

## Project structure

```
backend/
  main.py              FastAPI app, request validation, routes
  config.py            Settings (env-driven) and model constants
  sessions.py          Per-user session store (TTL + LRU)
  fusion.py            Multimodal fusion engine
  keystroke_engine.py  CNN-LSTM keystroke model + rolling baselines
  facial_engine.py     DeepFace facial emotion
  text_analyzer.py     Text sentiment entry point
  llm_client.py        Gemini client + offline fallbacks
  llm_adapter.py       Zone → prompt / temperature / memory adaptation
frontend/              Plain HTML/CSS/JS UI (VA gauge, signal cards, adaptation panel)
models/                Trained weights (.pt/.onnx) and normalisation params (.npy/.pkl)
notebooks/             Research and training notebooks (keystroke, EEG)
tests/                 pytest suite
global_tracker.py      Optional desktop keystroke tracker
```

## Privacy and security notes
* Keystroke capture records **key codes and timings only** for the chat box. The desktop tracker records timings only while it is switched on.
* Webcam frames are analysed in memory and are **never stored**.
* With a Gemini key set, message text is sent to Google's API.
* All model output shown in the UI is HTML-escaped before it is rendered. API input is checked against size and type limits.
* State is kept **in memory** in a single process. Run with **one worker** (`--workers 1`). Scaling out would need a shared store (for example Redis) for sessions.
* The emotion estimates are experimental research signals. They are **not** a clinical or diagnostic tool.

## Acknowledgments
The keystroke models draw on the **EmoSurv** typing-biometrics dataset. The EEG research notebooks draw on **EmoEEG**. All offline data processing and the original deep learning research were done on these controlled benchmarks.
