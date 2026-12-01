"""Configuration for VaaniX TTS app."""

import os

from src.language_registry import DEFAULT_LANGUAGE_CODE, get_language

# Default language (Telugu) - preserved as the verified runtime default.
DEFAULT_LANGUAGE = os.environ.get("VAANIX_DEFAULT_LANGUAGE", DEFAULT_LANGUAGE_CODE)
_DEFAULT_LANG = get_language(DEFAULT_LANGUAGE) if DEFAULT_LANGUAGE in {"te-IN", "hi-IN", "en-IN"} else get_language(DEFAULT_LANGUAGE_CODE)

# Current model/config reflect the verified Telugu Spanda default. Future phases
# may resolve these per language/engine after verification.
MODEL_ID = get_language(DEFAULT_LANGUAGE_CODE).model_id
MODEL_NAME = "Vachik Spanda Telugu Call-Centre 5M"
SAMPLE_RATE = get_language(DEFAULT_LANGUAGE_CODE).sample_rate_hz
APP_NAME = "VaaniX"
APP_TAGLINE = "AI-Powered Indic Text-to-Speech Platform"

# Default sample from official model card
DEFAULT_TEXT = "నమస్కారం, కస్టమర్ కేర్‌కు స్వాగతం. చెప్పండి, నేను మీకు ఎలా సహాయం చేయగలను?"

MAX_TEXT_CHARS = 500
OUTPUT_DIR = "outputs"

# Future engine selection hooks (Phase 1: only spanda-onnx is implemented).
DEFAULT_ENGINE = os.environ.get("VAANIX_TTS_ENGINE", "spanda-onnx")
SUPPORTED_LANGUAGE_CODES = ("te-IN", "hi-IN", "en-IN")
