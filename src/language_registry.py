"""Language capability registry for VaaniX.

This registry is the source of truth for language support claims. Only languages
with verified model availability and verified inference should be marked as
working/supported for runtime synthesis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LanguageCapability:
    code: str  # BCP-47 style code used by VaaniX, e.g. te-IN
    name: str
    script: str
    model_id: str
    model_family: str
    voice: str
    sample_rate_hz: int
    license: str
    engine: str
    model_available_verified: bool
    inference_verified: bool
    status: str  # verified | cataloged_pending_verification | unsupported
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# Phase 1 scope: Telugu, Hindi, English only.
# Hindi and English are cataloged from public Vachik Spanda model cards, but are
# NOT marked as working because model availability/inference have not been
# verified locally in this phase (no model downloads/installations performed).
LANGUAGE_REGISTRY: Dict[str, LanguageCapability] = {
    "te-IN": LanguageCapability(
        code="te-IN",
        name="Telugu",
        script="Telugu",
        model_id="viswamaicoe/vachik-spanda-telugu-callcentre-5M",
        model_family="Vachik Spanda",
        voice="synth_te_ccF",
        sample_rate_hz=16000,
        license="CC-BY-4.0",
        engine="spanda-onnx",
        model_available_verified=True,
        inference_verified=True,
        status="verified",
        notes=(
            "Existing VaaniX Telugu path. Real ONNX inference verified in project; "
            "model cached locally during prior work."
        ),
    ),
    "hi-IN": LanguageCapability(
        code="hi-IN",
        name="Hindi",
        script="Devanagari",
        model_id="viswamaicoe/vachik-spanda-hindi-5M",
        model_family="Vachik Spanda",
        voice="synth_hi_kk (config voice)",
        sample_rate_hz=16000,
        license="CC-BY-4.0",
        engine="spanda-onnx",
        model_available_verified=True,
        inference_verified=True,
        status="verified",
        notes=(
            "Verified in Phase 2 with real ONNX inference using official Vachik Spanda Hindi model. "
            "Deterministic Devanagari frontend; digits/Latin rejected."
        ),
    ),
    "en-IN": LanguageCapability(
        code="en-IN",
        name="English",
        script="Latin",
        model_id="viswamaicoe/vachik-spanda-english-5M",
        model_family="Vachik Spanda",
        voice="synth_en_kk (config voice)",
        sample_rate_hz=16000,
        license="Apache-2.0",
        engine="spanda-onnx",
        model_available_verified=True,
        inference_verified=True,
        status="verified",
        notes=(
            "Verified in Phase 2 with real ONNX inference using official Vachik Spanda English model. "
            "English frontend uses espeak-ng IPA mapping (pragmatic integration); "
            "not identical to official vachik misaki pipeline. Human listening QA recommended."
        ),
    ),
}

DEFAULT_LANGUAGE_CODE = "te-IN"


def get_language(code: str) -> LanguageCapability:
    try:
        return LANGUAGE_REGISTRY[code]
    except KeyError as e:
        raise KeyError(f"Unsupported language code: {code}") from e


def list_languages() -> List[LanguageCapability]:
    return [LANGUAGE_REGISTRY[k] for k in LANGUAGE_REGISTRY]


def list_verified_languages() -> List[LanguageCapability]:
    return [lang for lang in list_languages() if lang.status == "verified" and lang.inference_verified]


def is_runtime_supported(code: str) -> bool:
    lang = LANGUAGE_REGISTRY.get(code)
    return bool(lang and lang.status == "verified" and lang.inference_verified)


def get_default_language() -> LanguageCapability:
    return get_language(DEFAULT_LANGUAGE_CODE)
