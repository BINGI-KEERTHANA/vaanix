"""VaaniX - AI-Powered Indic Text-to-Speech Platform."""

from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import gradio as gr
from starlette.responses import JSONResponse

from src.config import APP_NAME, APP_TAGLINE, DEFAULT_LANGUAGE, DEFAULT_TEXT, MAX_TEXT_CHARS
from src.language_registry import get_language, is_runtime_supported, list_languages
from src.tts_engine import (
    SUPPORTED_LANGUAGE_CODES,
    _log_rss,
    _rss_mb,
    clear_engine_cache,
    get_engine,
    loaded_engine_codes,
    synthesize_to_wav,
)

logger = logging.getLogger(__name__)


OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_WAV_TTL_SECONDS = max(60, int(os.environ.get("VAANIX_TEMP_WAV_TTL_SECONDS", "3600")))
TEMP_WAV_MAX_FILES = max(10, int(os.environ.get("VAANIX_TEMP_WAV_MAX_FILES", "200")))


def cleanup_old_wav_files(now: float | None = None) -> int:
    """Remove old generated WAV files from OUTPUT_DIR. Returns count removed."""
    now = now if now is not None else time.time()
    removed = 0
    try:
        files = sorted(OUTPUT_DIR.glob("vaanix_*.wav"), key=lambda p: p.stat().st_mtime)
        # Remove by age
        for p in files:
            try:
                age = now - p.stat().st_mtime
                if age >= TEMP_WAV_TTL_SECONDS:
                    p.unlink(missing_ok=True)
                    removed += 1
            except Exception:
                pass
        # Cap total count (remove oldest remaining)
        remaining = sorted(OUTPUT_DIR.glob("vaanix_*.wav"), key=lambda p: p.stat().st_mtime)
        if len(remaining) > TEMP_WAV_MAX_FILES:
            for p in remaining[: len(remaining) - TEMP_WAV_MAX_FILES]:
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except Exception:
                    pass
    except Exception as e:
        logger.warning("temp_wav_cleanup_failed: %s", e)
    return removed

SAMPLES_BY_LANG = {
    "te-IN": [
        "నమస్కారం, కస్టమర్ కేర్‌కు స్వాగతం. చెప్పండి, నేను మీకు ఎలా సహాయం చేయగలను?",
        "మీ రీఫండ్ ఐదు పని దినాలలో మీ ఖాతాలో జమ అవుతుంది.",
        "మీ ఫిర్యాదు నమోదు చేయబడింది. దయచేసి వేచి ఉండండి.",
    ],
    "hi-IN": [
        "नमस्ते, कस्टमर केयर में आपका स्वागत है। बताइए, मैं आपकी क्या सहायता कर सकती हूँ?",
        "आपका रिफ़ंड पाँच कार्यदिवसों में आपके खाते में आ जाएगा।",
        "आपकी शिकायत दर्ज कर ली गई है। कृपया प्रतीक्षा कीजिए।",
    ],
    "en-IN": [
        "Hello, welcome to customer care. How can I help you today?",
        "Your refund will reach your account within five working days.",
        "Your complaint has been registered. Please wait.",
    ],
}
SAMPLES = SAMPLES_BY_LANG["te-IN"]

# Load default (Telugu) model once at startup; other languages lazy-load on demand.
STARTUP_ERROR = None
try:
    _engine = get_engine()
    _engine.ensure_loaded()
    MODEL_READY = True
except Exception as e:
    _engine = None
    MODEL_READY = False
    STARTUP_ERROR = str(e)


def _count(text: str) -> str:
    n = len(text or "")
    return f"{n} / 500 characters"


def _language_choices():
    choices = []
    for lang in list_languages():
        label = f"{lang.name} ({lang.code})"
        if not is_runtime_supported(lang.code):
            label += " — pending verification"
        choices.append((label, lang.code))
    return choices


def _validate_request(text: str, language_code: str) -> tuple[str, str, object]:
    """Server-side validation. Returns (text, language_code, lang). Raises ValueError on invalid input."""
    language_code = (language_code or "").strip()
    if language_code not in SUPPORTED_LANGUAGE_CODES:
        raise ValueError(
            f"Unsupported language code: {language_code or '<empty>'}. "
            f"Supported languages: {', '.join(SUPPORTED_LANGUAGE_CODES)}"
        )
    lang = get_language(language_code)
    if not is_runtime_supported(language_code):
        raise ValueError(
            f"{lang.name} ({lang.code}) is not yet verified for runtime synthesis."
        )
    text = (text or "").strip()
    if not text:
        raise ValueError(f"Please enter {lang.name} text to generate speech.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long. Maximum {MAX_TEXT_CHARS} characters.")
    return text, language_code, lang


def generate_speech(text: str, language_code: str = DEFAULT_LANGUAGE):
    """Generate speech with UI state updates to prevent duplicate clicks."""
    # Opportunistic temp cleanup (cheap, bounded).
    cleanup_old_wav_files()

    try:
        text, language_code, lang = _validate_request(text, language_code)
    except ValueError as ve:
        yield (
            gr.update(value=None),
            gr.update(value=None, interactive=False),
            gr.update(value=str(ve)),
            gr.update(interactive=True, value="Generate Speech"),
        )
        return
    except Exception:
        yield (
            gr.update(value=None),
            gr.update(value=None, interactive=False),
            gr.update(value="Invalid request."),
            gr.update(interactive=True, value="Generate Speech"),
        )
        return

    if not MODEL_READY:
        # Allow model to be loaded lazily on first real request even if startup preload failed.
        # But keep behavior clear.
        pass

    # Loading state
    yield (
        gr.update(),
        gr.update(value=None, interactive=False),
        gr.update(value="Generating your audio..."),
        gr.update(interactive=False, value="Generating..."),
    )

    out_path = OUTPUT_DIR / f"vaanix_{uuid.uuid4().hex[:10]}.wav"
    try:
        t0 = time.time()
        wav_path, _sr = synthesize_to_wav(text, str(out_path), language_code=language_code)
        elapsed = time.time() - t0
        yield (
            gr.update(value=wav_path),
            gr.update(value=wav_path, interactive=True),
            gr.update(value=f"Audio ready in {elapsed:.2f}s."),
            gr.update(interactive=True, value="Generate Speech"),
        )
    except ValueError as ve:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        yield (
            gr.update(value=None),
            gr.update(value=None, interactive=False),
            gr.update(value=f"{ve}"),
            gr.update(interactive=True, value="Generate Speech"),
        )
    except RuntimeError as re:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        yield (
            gr.update(value=None),
            gr.update(value=None, interactive=False),
            gr.update(value=str(re)),
            gr.update(interactive=True, value="Generate Speech"),
        )
    except Exception:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        logger.exception("speech_generation_failed lang=%s", language_code)
        yield (
            gr.update(value=None),
            gr.update(value=None, interactive=False),
            gr.update(value="Something went wrong while generating audio. Please try again."),
            gr.update(interactive=True, value="Generate Speech"),
        )


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');

:root {
  --bg: #0b1020;
  --bg2: #111833;
  --card: rgba(255,255,255,0.04);
  --card-border: rgba(255,255,255,0.08);
  --text: #eef2ff;
  --muted: #a5b4d6;
  --accent: #7c6cff;
  --accent2: #9b5cff;
  --accent-soft: rgba(124,108,255,0.16);
  --success: #34d399;
  --danger: #fb7185;
  --shadow: 0 20px 60px rgba(0,0,0,0.35);
}

html, body {
  overflow-x: hidden !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: #0b1020 !important;
}

gradio-app {
  background: #0b1020 !important;
  display: block !important;
  min-height: 100vh !important;
}

body, gradio-app, .gradio-container {
  background: radial-gradient(1200px 600px at 10% -10%, rgba(124,108,255,0.22), transparent 60%),
              radial-gradient(900px 500px at 100% 0%, rgba(155,92,255,0.18), transparent 55%),
              linear-gradient(180deg, #0b1020 0%, #0a0f1d 100%) !important;
  color: var(--text) !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  max-width: min(1440px, 96vw) !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 0 24px 32px !important;
  overflow-x: hidden !important;
  box-sizing: border-box !important;
}
.gradio-container *, .gradio-container *::before, .gradio-container *::after {box-sizing: border-box !important;}
.gradio-container img, .gradio-container video, .gradio-container svg {max-width: 100% !important; height: auto;}

/* Hide Gradio footer */
footer {display: none !important;}
#vg-header, .vg-header {margin-top: 18px;}

.vx-nav {
  display:flex; align-items:center; justify-content:space-between;
  padding: 18px 22px; margin: 18px 0 10px;
  background: rgba(255,255,255,0.03);
  border: 1px solid var(--card-border);
  border-radius: 18px;
  backdrop-filter: blur(10px);
}
.vx-brand {display:flex; align-items:center; gap:12px;}
.vx-logo {
  width:42px; height:42px; border-radius:12px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  display:flex; align-items:center; justify-content:center;
  font-weight:800; color:white; font-size:18px;
  box-shadow: 0 10px 30px rgba(124,108,255,0.45);
}
.vx-name {font-family:'Manrope',sans-serif; font-size:1.45rem; font-weight:800; letter-spacing:-0.02em; color:var(--text);}
.vx-tagline {font-size:0.86rem; color:var(--muted); margin-top:2px;}
.vx-nav-links {display:flex; gap:18px; color:var(--muted); font-size:0.92rem; font-weight:500;}
.vx-nav-links span {padding:8px 10px; border-radius:10px; transition:all .2s ease;}
.vx-nav-links span:hover {color:var(--text); background:rgba(255,255,255,0.04);}

.vx-hero {
  display:grid; grid-template-columns: 1.2fr 0.8fr; gap:28px;
  padding: 34px 30px; margin: 14px 0 22px;
  background: linear-gradient(135deg, rgba(124,108,255,0.12), rgba(255,255,255,0.02));
  border: 1px solid var(--card-border);
  border-radius: 24px;
  box-shadow: var(--shadow);
  overflow:hidden;
}
.vx-hero h1 {
  font-family:'Manrope',sans-serif;
  font-size: clamp(2rem, 4.8vw, 3.6rem);
  line-height:1.08; margin:0 0 14px; font-weight:800; letter-spacing:-0.03em;
  color: #f8faff;
}
.vx-hero p {font-size:1.05rem; color:var(--muted); line-height:1.7; max-width:640px; margin:0;}
.vx-badge {
  display:inline-flex; align-items:center; gap:8px;
  padding:8px 12px; border-radius:999px; margin-bottom:16px;
  background: rgba(124,108,255,0.14); color:#c7beff;
  border:1px solid rgba(124,108,255,0.25); font-size:0.82rem; font-weight:600;
}
.vx-wave {
  min-height:220px; border-radius:20px; position:relative;
  background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
  border:1px solid rgba(255,255,255,0.06);
  display:flex; align-items:center; justify-content:center; overflow:hidden;
}
.vx-wave-bars {display:flex; gap:8px; align-items:flex-end; height:120px;}
.vx-wave-bars span {
  width:10px; border-radius:999px;
  background: linear-gradient(180deg, #b7aaff, #7c6cff);
  animation: vxPulse 1.4s ease-in-out infinite;
  box-shadow: 0 0 20px rgba(124,108,255,0.25);
}
.vx-wave-bars span:nth-child(2){animation-delay:.1s;height:55px}
.vx-wave-bars span:nth-child(3){animation-delay:.2s;height:90px}
.vx-wave-bars span:nth-child(4){animation-delay:.3s;height:45px}
.vx-wave-bars span:nth-child(5){animation-delay:.4s;height:110px}
.vx-wave-bars span:nth-child(6){animation-delay:.5s;height:65px}
.vx-wave-bars span:nth-child(7){animation-delay:.6s;height:95px}
.vx-wave-bars span:nth-child(8){animation-delay:.7s;height:50px}
.vx-wave-bars span:nth-child(9){animation-delay:.8s;height:75px}
.vx-wave-bars span:nth-child(1){height:40px}
@keyframes vxPulse {0%,100%{transform:scaleY(.55); opacity:.75} 50%{transform:scaleY(1); opacity:1}}

.vx-section {
  background: #151E35 !important;
  border: 1px solid #344365 !important;
  border-radius: 16px !important;
  padding: 28px !important;
  margin-bottom: 24px !important;
  box-shadow: 0 8px 30px rgba(0,0,0,0.25) !important;
  backdrop-filter: none !important;
}
/* Force all nested Gradio wrappers inside cards to be dark/transparent */
.vx-section .styler,
.vx-section .gr-group,
.vx-section .block,
.vx-section .wrap,
.vx-section .form,
.vx-section .html-container,
.vx-section .prose,
.vx-section [data-testid="block-info"],
.vx-section [class*="container"],
.vx-section [class*="wrap"] {
  background: transparent !important;
  background-color: transparent !important;
  border-color: transparent !important;
  box-shadow: none !important;
}
.vx-section .styler {background: #151E35 !important;}
.vx-section-title {
  font-family:'Manrope',sans-serif;
  font-size:1.3rem; font-weight:700; color:#FFFFFF !important; margin:0 0 6px;
}
.vx-section-sub {color:#C3CCE0 !important; font-size:0.94rem; margin-bottom:20px; line-height:1.5;}

/* Gradio component overrides */
.gradio-container .gr-block.gr-box, .gradio-container .gr-group, .gradio-container .gr-panel {
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.gradio-container label span, .gradio-container .label-wrap span {
  color: #C3CCE0 !important; font-weight: 600 !important; font-size: 0.86rem !important;
}
.gradio-container textarea,
.gradio-container input,
.gradio-container input[type="text"],
.gradio-container [data-testid="textbox"] textarea,
.gradio-container [data-testid="textbox"] input {
  background-color: #0B1428 !important;
  border: 1px solid #344365 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  caret-color: #FFFFFF !important;
  border-radius: 12px !important;
  font-size: 1rem !important;
  transition: border-color .2s ease, box-shadow .2s ease !important;
}
.gradio-container textarea:focus,
.gradio-container input:focus,
.gradio-container input[type="text"]:focus {
  border-color: rgba(124,108,255,0.7) !important;
  box-shadow: 0 0 0 4px rgba(124,108,255,0.15) !important;
  outline: none !important;
}
.gradio-container textarea::placeholder,
.gradio-container input::placeholder {
  color: #AEBBD5 !important;
  -webkit-text-fill-color: #AEBBD5 !important;
  opacity: 1 !important;
}
.gradio-container .wrap, .gradio-container .form,
.gradio-container [class*="input-container"],
.gradio-container [class*="container"] {
  background: transparent !important;
}
.gradio-container .block {background: transparent !important;}

/* Defensive textbox fix: keep main text input dark navy on all states/language switches */
.gradio-container #vx-text,
.gradio-container #vx-text > div,
.gradio-container #vx-text label,
.gradio-container #vx-text .input-container,
.gradio-container #vx-text .wrap,
.gradio-container #vx-text .form,
.gradio-container #vx-text [class*="container"] {
  background: transparent !important;
  background-color: transparent !important;
}
.gradio-container #vx-text textarea,
.gradio-container #vx-text textarea:focus,
.gradio-container #vx-text textarea:hover,
.gradio-container #vx-text textarea:active,
.gradio-container #vx-text textarea:disabled,
.gradio-container #vx-text textarea[readonly] {
  background-color: #0B1428 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  caret-color: #FFFFFF !important;
  border: 1px solid #344365 !important;
}
.gradio-container #vx-text textarea::placeholder {
  color: #AEBBD5 !important;
  -webkit-text-fill-color: #AEBBD5 !important;
  opacity: 1 !important;
}

/* Buttons */
.vx-primary button, button.vx-primary, .gradio-container .primary {
  background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
  border: none !important;
  color: white !important;
  font-weight: 700 !important;
  border-radius: 14px !important;
  padding: 12px 22px !important;
  min-height: 52px;
  box-shadow: 0 12px 30px rgba(124,108,255,0.35) !important;
  transition: transform .15s ease, box-shadow .2s ease, filter .2s ease !important;
}
.vx-primary button:hover, button.vx-primary:hover, .gradio-container .primary:hover {
  transform: translateY(-1px);
  filter: brightness(1.05);
  box-shadow: 0 16px 35px rgba(124,108,255,0.45) !important;
}
.vx-secondary button, button.vx-secondary {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(255,255,255,0.1) !important;
  color: var(--text) !important;
  font-weight: 600 !important;
  border-radius: 14px !important;
  min-height: 52px;
  transition: all .2s ease !important;
}
.vx-secondary button:hover, button.vx-secondary:hover {
  background: rgba(255,255,255,0.08) !important;
  border-color: rgba(255,255,255,0.18) !important;
}

/* Download button: match Generate Speech */
.vx-download-full, .vx-download-full button, .vx-download-full a {
  width: 100% !important;
  display: block !important;
}
.vx-download-full button, .vx-download-full a[download], .vx-download-full a {
  background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
  border: none !important;
  color: #FFFFFF !important;
  font-weight: 700 !important;
  font-size: 1rem !important;
  border-radius: 14px !important;
  min-height: 52px !important;
  padding: 12px 22px !important;
  box-shadow: 0 12px 30px rgba(124,108,255,0.35) !important;
  transition: transform .15s ease, box-shadow .2s ease, filter .2s ease !important;
  text-align: center !important;
  text-decoration: none !important;
}
.vx-download-full button:hover, .vx-download-full a[download]:hover, .vx-download-full a:hover {
  transform: translateY(-1px);
  filter: brightness(1.05);
  box-shadow: 0 16px 35px rgba(124,108,255,0.45) !important;
}
.vx-download-full button:disabled, .vx-download-full[aria-disabled="true"] a,
.vx-download-full .disabled {
  opacity: 0.55 !important;
  cursor: not-allowed !important;
  transform: none !important;
  filter: none !important;
}

/* Sample cards */
.vx-sample-row {display:flex; gap:10px; flex-wrap:wrap; margin-top:6px;}
.vx-sample-row button {
  background: rgba(124,108,255,0.08) !important;
  border: 1px solid rgba(124,108,255,0.2) !important;
  color: #d8d2ff !important;
  border-radius: 12px !important;
  padding: 10px 14px !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  min-height: unset !important;
  text-align:left !important;
  transition: all .2s ease !important;
}
.vx-sample-row button:hover {
  background: rgba(124,108,255,0.18) !important;
  border-color: rgba(124,108,255,0.4) !important;
  transform: translateY(-1px);
}

/* Audio and file */
.gradio-container audio {
  width: 100% !important;
  border-radius: 12px !important;
  filter: invert(0.92) hue-rotate(180deg) saturate(0.7) brightness(0.95);
}
.gradio-container .file-preview, .gradio-container .audio-container, .gradio-container [data-testid="audio"] {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.08) !important;
  border-radius: 14px !important;
}
.gradio-container .download, .gradio-container a[download] {
  color: #c7beff !important;
}

/* Status */
.vx-status textarea, .vx-status input {
  font-weight: 500 !important;
  color: #dbe4ff !important;
  -webkit-text-fill-color: #dbe4ff !important;
  background: rgba(124,108,255,0.06) !important;
  border: 1px solid rgba(124,108,255,0.15) !important;
}

/* Counter */
.vx-counter textarea, .vx-counter input {
  text-align: right !important;
  color: #b7c5e6 !important;
  -webkit-text-fill-color: #b7c5e6 !important;
  font-size: 0.82rem !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: unset !important;
  box-shadow: none !important;
}

/* White component fixes */
.gradio-container [data-testid="file"],
.gradio-container [data-testid="audio"],
.gradio-container .file-preview,
.gradio-container .audio-container,
.gradio-container .wrap.svelte-* {
  background: rgba(255,255,255,0.04) !important;
  color: var(--text) !important;
}
.gradio-container .file-preview *, .gradio-container [data-testid="file"] * {
  color: #dbe4ff !important;
}

/* Responsive */
@media (max-width: 900px) {
  .vx-hero {grid-template-columns: 1fr; padding: 26px 20px;}
  .vx-wave {min-height: 170px;}
  .vx-nav-links {display:none;}
}
@media (max-width: 640px) {
  .gradio-container {padding: 0 12px 28px !important;}
  .vx-nav {padding: 14px 16px;}
  .vx-name {font-size:1.25rem;}
  .vx-tagline {font-size:0.78rem;}
  .vx-section {padding: 18px !important; border-radius: 18px !important;}
  .vx-hero h1 {font-size: 2rem;}
  .vx-section, .vx-section > *, .vx-section [class*="block"], .vx-section [class*="styler"],
  .vx-section [class*="wrap"], .vx-section [class*="column"],
  .gradio-container [class*="column"], .gradio-container .wrap, .gradio-container .contain, .gradio-container main {
    width: 100% !important; max-width: 100% !important; min-width: 0 !important; flex: 1 1 100% !important;
  }
  .vx-section [class*="row"] {flex-wrap: wrap !important; flex-direction: column !important; width: 100% !important;}
  .vx-section [class*="row"] > * {flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; min-width: 0 !important;}
  .vx-primary, .vx-primary button, .vx-download-full, .vx-download-full button, .vx-download-full a,
  button.vx-primary, .gradio-container .primary {width: 100% !important; max-width: 100% !important; display: block !important;}
}

/* Dropdown - match original theme (Gradio 6.32.0) */
.gradio-container [data-testid="dropdown"] input,
.gradio-container [data-testid="dropdown"] .wrap,
.gradio-container [data-testid="dropdown"] .secondary-wrap,
.gradio-container [data-testid="dropdown"] .wrap-inner,
.gradio-container input[role="combobox"][aria-label="Language"],
.gradio-container .wrap.svelte-1xfsv4t,
.gradio-container .secondary-wrap.svelte-1xfsv4t {
  background-color: #0B1428 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border-color: #344365 !important;
}
.gradio-container [data-testid="dropdown"] svg,
.gradio-container .icon-wrap.svelte-1xfsv4t svg,
.gradio-container .dropdown-arrow {
  color: #C3CCE0 !important;
  fill: #C3CCE0 !important;
}
/* Expanded menu container */
.gradio-container .options.svelte-1ou0lab,
.gradio-container div.options,
.gradio-container [role="listbox"],
.gradio-container ul.option-list,
.gradio-container [data-testid="dropdown"] [role="listbox"] {
  background-color: #0B1428 !important;
  color: #FFFFFF !important;
  border-color: #344365 !important;
}
/* All option items - cover Gradio 6 classes (item, option, bg-gray-100, dark:bg-gray-600, selected, active) */
.gradio-container [role="option"],
.gradio-container [data-testid="dropdown-option"],
.gradio-container li.item,
.gradio-container .options li,
.gradio-container ul.option-list li,
.gradio-container .item.svelte-1ou0lab,
.gradio-container .bg-gray-100,
.gradio-container .dark\:bg-gray-600 {
  background-color: #0B1428 !important;
  background: #0B1428 !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
/* Hover/focus/active/selected states */
.gradio-container [role="option"]:hover,
.gradio-container [role="option"]:focus,
.gradio-container [role="option"].active,
.gradio-container [role="option"].selected,
.gradio-container [data-testid="dropdown-option"]:hover,
.gradio-container [data-testid="dropdown-option"].active,
.gradio-container [data-testid="dropdown-option"].selected,
.gradio-container li.item:hover,
.gradio-container li.item.active,
.gradio-container li.item.selected,
.gradio-container .item.svelte-1ou0lab:hover,
.gradio-container .item.svelte-1ou0lab.active,
.gradio-container .item.svelte-1ou0lab.selected {
  background-color: #24314f !important;
  background: #24314f !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
/* Ensure checkmark/icon in selected option is visible */
.gradio-container [role="option"] svg,
.gradio-container [data-testid="dropdown-option"] svg {
  color: #c7beff !important;
  fill: #c7beff !important;
}
"""


def healthz_response():
    # Lightweight health endpoint: MUST NOT load models.
    rss = _rss_mb()
    return JSONResponse(
        {
            "status": "ok",
            "app": APP_NAME,
            "default_language": DEFAULT_LANGUAGE,
            "supported_languages": list(SUPPORTED_LANGUAGE_CODES),
            "model_ready": bool(MODEL_READY),
            "loaded_engines": loaded_engine_codes(),
            "espeak_ng_available": shutil.which("espeak-ng") is not None,
            "rss_mb": rss,
        }
    )


SHARE_JS = r"""
async (audioVal) => {
  const status = (msg) => msg;
  try {
    let src = '';
    const audioEl = document.querySelector('[data-testid="audio"] audio, audio');
    if (audioEl && audioEl.src) src = audioEl.src;
    if (audioEl && !src && audioEl.currentSrc) src = audioEl.currentSrc;
    if (!src) {
      const dl = document.querySelector('a[data-testid="download-link"][href], a[download][href*="file="], a[download][href]');
      if (dl && dl.href) src = dl.href;
    }
    if (!src && typeof audioVal === 'string') src = audioVal;
    if (!src && audioVal && typeof audioVal === 'object') src = audioVal.url || audioVal.path || audioVal.data || '';
    if (!src || src === window.location.href || src === 'about:blank') {
      return status('No audio available to share yet. Generate speech first.');
    }
    if (src.startsWith('/')) src = window.location.origin + src;
    if (src.startsWith('file://')) {
      return status('Unable to share a local file path. Please download the WAV and share it manually.');
    }

    // Try native file sharing
    if (navigator.canShare) {
      try {
        const resp = await fetch(src);
        if (resp.ok) {
          const blob = await resp.blob();
          const ext = (blob.type && blob.type.includes('mpeg')) ? 'mp3' : 'wav';
          const file = new File([blob], `vaanix-audio.${ext}`, { type: blob.type || 'audio/wav' });
          if (navigator.canShare({ files: [file] })) {
            await navigator.share({ files: [file], title: 'VaaniX Audio', text: 'Generated with VaaniX' });
            return status('Audio shared successfully.');
          }
        }
      } catch (e) {
        // fall through to URL share/copy
        if (e && e.name === 'AbortError') return status('Share cancelled.');
      }
    }
    // Try URL share
    if (navigator.share) {
      try {
        await navigator.share({ title: 'VaaniX Audio', url: src });
        return status('Audio link shared successfully.');
      } catch (e) {
        if (e && e.name === 'AbortError') return status('Share cancelled.');
      }
    }
    // Fallback: copy URL
    try {
      await navigator.clipboard.writeText(src);
      return status('Sharing not supported on this browser. Audio link copied to clipboard.');
    } catch (e) {
      // Last fallback
      const ta = document.createElement('textarea');
      ta.value = src; document.body.appendChild(ta); ta.select();
      document.execCommand('copy'); document.body.removeChild(ta);
      return status('Sharing not supported on this browser. Audio link copied to clipboard.');
    }
  } catch (e) {
    return status('Unable to share audio. You can download the WAV and share it manually.');
  }
}
"""


def build_app():
    with gr.Blocks(title=APP_NAME) as demo:
        gr.HTML(
            f"""
            <div class="vx-nav">
              <div class="vx-brand">
                <div class="vx-logo">V</div>
                <div>
                  <div class="vx-name">{APP_NAME}</div>
                  <div class="vx-tagline">{APP_TAGLINE}</div>
                </div>
              </div>
              <div class="vx-nav-links">
                <span>Studio</span>
                <span>Features</span>
                <span>About</span>
              </div>
            </div>

            <div class="vx-hero">
              <div>
                <div class="vx-badge">✨ Premium Voice Studio</div>
                <h1>Give Your Words a Voice</h1>
                <p>Transform Telugu text into natural-sounding speech in seconds. Crafted for clarity, warmth, and a seamless listening experience.</p>
              </div>
              <div class="vx-wave" aria-hidden="true">
                <div class="vx-wave-bars">
                  <span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span>
                </div>
              </div>
            </div>
            """
        )

        with gr.Group(elem_classes=["vx-section"]):
            gr.HTML(
                """
                <div class="vx-section-title">Voice Studio</div>
                <div class="vx-section-sub">Write or paste your Telugu text, pick a sample, and create studio-quality audio.</div>
                """
            )
            language_input = gr.Dropdown(
                label="Language",
                choices=_language_choices(),
                value=DEFAULT_LANGUAGE,
                interactive=True,
            )
            text_input = gr.Textbox(
                label="Telugu Text",
                placeholder="మీ తెలుగు వచనాన్ని ఇక్కడ టైప్ చేయండి...",
                value=DEFAULT_TEXT,
                lines=6,
                max_lines=12,
                elem_id="vx-text",
            )
            counter = gr.Textbox(
                value=_count(DEFAULT_TEXT),
                show_label=False,
                interactive=False,
                container=False,
                elem_classes=["vx-counter"],
            )

            gr.HTML('<div style="color:#a5b4d6;font-size:0.84rem;font-weight:600;margin:8px 0 8px;">Try a sample</div>')
            with gr.Row(elem_classes=["vx-sample-row"]):
                s1 = gr.Button(SAMPLES[0][:42] + "…", size="sm")
                s2 = gr.Button(SAMPLES[1][:42] + "…", size="sm")
                s3 = gr.Button(SAMPLES[2][:42] + "…", size="sm")

            with gr.Row():
                clear_btn = gr.Button("Clear Text", elem_classes=["vx-secondary"])
                generate_btn = gr.Button("Generate Speech", variant="primary", elem_classes=["vx-primary"])

        with gr.Group(elem_classes=["vx-section"]):
            gr.HTML(
                """
                <div class="vx-section-title">Audio Output</div>
                <div class="vx-section-sub">Listen to your generated speech and download the WAV file.</div>
                """
            )
            status = gr.Textbox(
                label="Status",
                value="Ready when you are.",
                interactive=False,
                lines=2,
                elem_classes=["vx-status"],
            )
            audio_out = gr.Audio(
                label="Generated Speech",
                type="filepath",
                interactive=False,
                buttons=["download"],
            )
            with gr.Row():
                share_btn = gr.Button(
                    "Share Audio",
                    variant="secondary",
                    elem_classes=["vx-secondary"],
                )
                download_btn = gr.DownloadButton(
                    "Download WAV",
                    value=None,
                    variant="primary",
                    size="lg",
                    interactive=False,
                    elem_classes=["vx-primary", "vx-download-full"],
                )

        # Events
        def _samples_for(lang_code):
            samples = SAMPLES_BY_LANG.get(lang_code or DEFAULT_LANGUAGE, SAMPLES_BY_LANG[DEFAULT_LANGUAGE])
            return samples

        def _on_language_change(lang_code):
            samples = _samples_for(lang_code)
            labels = {
                "te-IN": "Telugu Text",
                "hi-IN": "Hindi Text",
                "en-IN": "English Text",
            }
            placeholders = {
                "te-IN": "మీ తెలుగు వచనాన్ని ఇక్కడ టైప్ చేయండి...",
                "hi-IN": "अपना हिंदी पाठ यहाँ लिखें...",
                "en-IN": "Type your English text here...",
            }
            label = labels.get(lang_code, labels[DEFAULT_LANGUAGE])
            ph = placeholders.get(lang_code, placeholders[DEFAULT_LANGUAGE])
            return (
                gr.update(value=samples[0], placeholder=ph, label=label),
                _count(samples[0]),
                gr.update(value=samples[0][:42] + "…"),
                gr.update(value=samples[1][:42] + "…"),
                gr.update(value=samples[2][:42] + "…"),
            )

        text_input.change(fn=_count, inputs=[text_input], outputs=[counter])
        language_input.change(fn=_on_language_change, inputs=[language_input], outputs=[text_input, counter, s1, s2, s3])

        s1.click(fn=lambda lc: (_samples_for(lc)[0], _count(_samples_for(lc)[0])), inputs=[language_input], outputs=[text_input, counter])
        s2.click(fn=lambda lc: (_samples_for(lc)[1], _count(_samples_for(lc)[1])), inputs=[language_input], outputs=[text_input, counter])
        s3.click(fn=lambda lc: (_samples_for(lc)[2], _count(_samples_for(lc)[2])), inputs=[language_input], outputs=[text_input, counter])

        clear_btn.click(
            fn=lambda: ("", _count(""), None, gr.update(value=None, interactive=False), "Cleared. Ready for new text."),
            outputs=[text_input, counter, audio_out, download_btn, status],
        )

        generate_btn.click(
            fn=generate_speech,
            inputs=[text_input, language_input],
            outputs=[audio_out, download_btn, status, generate_btn],
        )

        share_btn.click(
            fn=None,
            inputs=[audio_out],
            outputs=[status],
            js=SHARE_JS,
        )

    @demo.app.get("/healthz")
    def healthz():
        return healthz_response()

    return demo


if __name__ == "__main__":
    import uvicorn
    from fastapi import FastAPI

    cleanup_old_wav_files()
    demo = build_app()
    demo.queue(default_concurrency_limit=1)

    fastapi_app = FastAPI()

    @fastapi_app.get("/healthz")
    def _healthz():
        return healthz_response()

    app = gr.mount_gradio_app(fastapi_app, demo, path="/", css=CUSTOM_CSS)
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
