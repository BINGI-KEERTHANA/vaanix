# VaaniX

**AI-Powered Indic Text-to-Speech Platform**

VaaniX is a multilingual Text-to-Speech web application using official VISWAM.AI Vachik Spanda models for **Telugu, Hindi, and English**.

## Verified Language Support

| Language | Code | Script | Model | License | Status | Sample rate | Format |
|---|---|---|---|---:|---|---:|---|
| Telugu | `te-IN` | Telugu | `viswamaicoe/vachik-spanda-telugu-callcentre-5M` | CC-BY-4.0 | **Verified** | 16 kHz | mono PCM_16 WAV |
| Hindi | `hi-IN` | Devanagari | `viswamaicoe/vachik-spanda-hindi-5M` | CC-BY-4.0 | **Verified** | 16 kHz | mono PCM_16 WAV |
| English | `en-IN` | Latin | `viswamaicoe/vachik-spanda-english-5M` | Apache-2.0 | **Verified** | 16 kHz | mono PCM_16 WAV |

All three use official Vachik Spanda ONNX models (encoder/decoder/conditioning/vocoder_step) with ONNX Runtime CPU inference. No third-party TTS fallback is used.

## Features

- Language selector for Telugu, Hindi, English
- Real speech generation using official Vachik Spanda ONNX models
- In-browser audio playback and WAV download
- Bounded LRU engine cache with safe unload/reload (default 1 loaded engine)
- Lightweight `/healthz` endpoint (does not load models)
- Server-side input validation and clear error handling
- Temporary WAV cleanup (TTL + max-file cap)
- CPU-compatible ONNX inference

## Technology Stack

- Python 3.11
- Gradio 6.x
- ONNX Runtime (CPU)
- NumPy, SoundFile
- Hugging Face Hub (model download/cache)
- espeak-ng (system dependency, required for English phonemization frontend)

## Model Details

- **Telugu:** `viswamaicoe/vachik-spanda-telugu-callcentre-5M` (CC-BY-4.0, 16kHz mono, 5.4MB int8 ONNX)
- **Hindi:** `viswamaicoe/vachik-spanda-hindi-5M` (CC-BY-4.0, 16kHz mono, 5.4MB int8 ONNX)
- **English:** `viswamaicoe/vachik-spanda-english-5M` (Apache-2.0, 16kHz mono, 5.4MB int8 ONNX)
- **Collection:** https://huggingface.co/collections/viswamaicoe/vachik-tts

> Note: This app performs direct ONNX inference using official model files with `onnxruntime`+`numpy`. The English frontend uses espeak-ng IPA mapping as a pragmatic integration; it is not identical to the official vachik misaki pipeline. Human listening QA is recommended.

## Local Installation

```bash
cd ~/projects/vachik-voice-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# System dependency for English frontend:
sudo apt-get install -y espeak-ng
```

## Local Run

```bash
cd ~/projects/vachik-voice-studio
source .venv/bin/activate
python app.py
```

Open `http://127.0.0.1:7860` or the port set by `PORT`.

## Environment Variables

| Variable | Default | Purpose |
|---|---:|---|
| `PORT` | `7860` | HTTP port. App binds to `0.0.0.0:$PORT` (Render-compatible). |
| `VAANIX_DEFAULT_LANGUAGE` | `te-IN` | Default UI language (`te-IN`, `hi-IN`, `en-IN`). |
| `VAANIX_TTS_ENGINE` | `spanda-onnx` | Engine selection hook (only `spanda-onnx` implemented). |
| `VAANIX_MAX_LOADED_ENGINES` | `1` | Bounded LRU engine cache size. Use `1` for Render Free memory safety. |
| `VAANIX_LOG_RSS` | off | Set `1` to log RSS from `/proc/self/status` at load/infer/unload events. |
| `VAANIX_TEMP_WAV_TTL_SECONDS` | `3600` | Remove generated `vaanix_*.wav` files older than this TTL. |
| `VAANIX_TEMP_WAV_MAX_FILES` | `200` | Cap number of generated WAV files kept in `outputs/`. |
| `HF_HOME` | HF default | Hugging Face cache location. On Render Free, filesystem is ephemeral. |

## Health Endpoint

`GET /healthz` returns lightweight JSON status and **does not load TTS models**. It reports app status, supported languages, loaded engine codes, espeak-ng availability, and RSS (Linux).

## Temporary Audio Files

Generated WAV files are written to `outputs/` as `vaanix_*.wav` for playback/download. They are temporary and cleaned up by TTL/max-file cleanup (on startup opportunity and during requests). On Render Free, filesystem is ephemeral; do not rely on persistent audio storage.

## Render Deployment (Docker Blueprint)

This repo includes `Dockerfile`, `render.yaml`, and `.dockerignore` for Render Docker deployment.

### Prerequisites
- A Render account.
- Repository pushed to GitHub/GitLab accessible by Render (or connected repo). 
- Do not include secrets; no API keys are required for public Hugging Face model downloads.

### Deploy Steps
1. In Render, create a new **Blueprint** or **Web Service** from the repo.
2. If using Blueprint, Render reads `render.yaml`.
3. Confirm settings:
   - Runtime: Docker
   - Health check path: `/healthz`
   - Plan: Free (for initial testing)
   - Environment variables as needed (see table above)
4. Deploy. The Docker image installs `espeak-ng` via apt and Python deps from `requirements.txt`.
5. Wait for build and startup. First request for a language may download its model from Hugging Face (cold start).

### Cold Start / Model Download Behavior
- Render Free filesystem is **ephemeral**. Hugging Face model cache may be lost on restart/redeploy/spin-down.
- Models are downloaded on demand when a language is first synthesized (Telugu is also preloaded at startup by default app behavior).
- Expect cold-start latency for model download and ONNX session initialization.
- Do not assume persistent disk on Free plan.

### Resource Limits / Render Free Assessment
- Render Free targets limited CPU and ~512MB RAM. **Do not assume this app is safe on 512MB without measured evidence.**
- VaaniX uses a bounded LRU engine cache (`VAANIX_MAX_LOADED_ENGINES=1` by default) to reduce memory risk by keeping at most one loaded engine.
- Local measurements (this dev machine, not Render) showed:
  - Isolated per-language process RSS after inference: ~107-110MB
  - All three engines loaded sequentially in one process (no Gradio): ~123.5MB final
  - Gradio app with Telugu preloaded: ~188MB RSS
- These local numbers are **not Render Free proof**. Render container overhead, concurrent requests, model downloads, and allocator behavior can differ. Measure actual Render logs/metrics before claiming compatibility.

## Android Phone Testing

1. Deploy to Render and confirm the service is healthy (`/healthz` returns 200).
2. Open the Render HTTPS URL on an Android phone browser (Chrome).
3. Select language, enter text, tap Generate Speech.
4. Verify audio playback and WAV download.
5. If using the existing Android WebView wrapper (`android/`), point it to the deployed HTTPS URL. Do not modify `android/` as part of Phase 3 deployment prep unless explicitly requested.

## Tests

```bash
source .venv/bin/activate
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Limitations / Notes

- **Digits not supported** in current frontend validation; write numbers in words.
- **Latin letters not supported** for Telugu/Hindi inputs; use the expected script.
- English frontend uses espeak-ng IPA mapping; pronunciation may differ from official vachik misaki pipeline. Human listening QA recommended.
- Output is 16 kHz mono PCM_16 WAV.
- Render Free 512MB compatibility is **not claimed** without actual Render measurement.

## Project Structure

```text
vachik-voice-studio/
  app.py
  Dockerfile
  render.yaml
  .dockerignore
  requirements.txt
  src/
    config.py
    language_registry.py
    tts_interface.py
    tts_engine.py
    g2p_hindi.py
    g2p_english.py
  tests/
  outputs/ (gitignored temporary WAVs)
  android/ (untracked, preserved; not modified by Phase 3)
```
