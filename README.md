# VaaniX

**AI-Powered Indic Text-to-Speech Platform**

VaaniX is a minimal Telugu Text-to-Speech web application powered by the real VISWAM.AI model [`viswamaicoe/vachik-spanda-telugu-callcentre-5M`](https://huggingface.co/viswamaicoe/vachik-spanda-telugu-callcentre-5M) from the [Vachik TTS collection](https://huggingface.co/collections/viswamaicoe/vachik-tts).

## Features

- Telugu text input with sample sentences
- Real speech generation using `viswamaicoe/vachik-spanda-telugu-callcentre-5M`
- In-browser audio playback
- WAV download of generated speech
- Clear validation/error messages
- CPU-compatible ONNX inference (no GPU required)
- Model loaded once and reused across requests

## Technology Stack

- Python 3.11
- Gradio 6.x (web UI)
- ONNX Runtime (CPU inference)
- NumPy, SoundFile
- Hugging Face Hub (model download/cache)

## Model

- **Model ID:** `viswamaicoe/vachik-spanda-telugu-callcentre-5M`
- **Model page:** https://huggingface.co/viswamaicoe/vachik-spanda-telugu-callcentre-5M
- **Collection:** https://huggingface.co/collections/viswamaicoe/vachik-tts
- **License:** CC-BY-4.0 (see model card for attribution details)
- **Output:** 16 kHz mono WAV (float32 generated, saved as PCM_16)

The application downloads the official ONNX model files from Hugging Face on first run and caches them in the local Hugging Face cache.

## Installation

```bash
cd ~/projects/vachik-voice-studio

# Use the existing project virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> Note: The model card documents `pip install vachik`; as of this build, the `vachik` package was not available on PyPI. This app performs inference directly using the official ONNX model files from the Hugging Face model repository with `onnxruntime` and `numpy`.

## Run the Application

```bash
cd ~/projects/vachik-voice-studio
source .venv/bin/activate
python app.py
```

Then open the local URL shown in the terminal (default: `http://127.0.0.1:7860`).

## How to Use

1. Enter Telugu text in the input box (or pick a sample sentence).
2. Click **Generate Speech**.
3. Listen to the generated audio in the player.
4. Download the WAV file using the download box.

## Input Notes / Limitations

- Designed for **Telugu script** input.
- **Digits are not supported** by the model; write numbers, dates, and amounts in words.
- **Latin letters/code-mixing are not supported** in this minimal demo.
- Output is **16 kHz mono**, suitable for telephony-style audio, not studio quality.
- Single voice/style: Telugu call-centre female voice (`synth_te_ccF` as provided by the model).
- First run may take time while model files are downloaded/cached.
- The text front-end in this demo is a minimal deterministic Telugu grapheme-to-phone mapper built for the model's documented phone set; unsupported characters are rejected with a clear error.

## Screenshots

_Add screenshots here after capturing the running UI._

## Project Structure

```text
vachik-voice-studio/
  app.py
  requirements.txt
  README.md
  .gitignore
  src/
    config.py
    tts_engine.py
  tests/
  outputs/        # generated at runtime (gitignored)
```
