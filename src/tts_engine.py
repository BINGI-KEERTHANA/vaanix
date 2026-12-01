"""Real ONNX inference for viswamaicoe/vachik-spanda-telugu-callcentre-5M.

This loads the official ONNX model files from Hugging Face and runs inference
with numpy + onnxruntime (CPU). The text front-end is a minimal deterministic
Telugu grapheme-to-phone mapper for the model's documented phone set.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

from .config import MAX_TEXT_CHARS, MODEL_ID, OUTPUT_DIR, SAMPLE_RATE
from .tts_interface import TTSEngineBase

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGE_CODES = ("te-IN", "hi-IN", "en-IN")
MAX_LOADED_ENGINES = max(1, int(os.environ.get("VAANIX_MAX_LOADED_ENGINES", "1")))
LOG_RSS = os.environ.get("VAANIX_LOG_RSS", "").strip().lower() in {"1", "true", "yes", "on"}


def _rss_mb() -> Optional[float]:
    """Best-effort RSS from /proc/self/status (Linux). Returns MB or None."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    # kB
                    return int(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def _log_rss(label: str) -> None:
    if not LOG_RSS:
        return
    rss = _rss_mb()
    if rss is None:
        logger.info("rss event=%s rss_mb=unavailable", label)
    else:
        logger.info("rss event=%s rss_mb=%.1f", label, rss)


# -------------------------
# Tokenizer / phone mapping
# -------------------------

# Phone inventory from official tokenizer.json
PHONES: List[str] = [
    "<pad>", "<bos>", "<eos>", "_", ",", ".", "?", "!",
    "a", "aa", "i", "ii", "u", "uu", "e", "ee", "o", "oo", "ae", "ao", "ai", "au", "~",
    "k", "kh", "g", "gh", "ng",
    "c", "ch", "j", "jh", "nj",
    "tx", "txh", "dx", "dxh", "nx",
    "t", "th", "d", "dh", "n",
    "p", "ph", "b", "bh", "m",
    "y", "r", "l", "w",
    "sh", "sx", "s", "h",
    "lx", "rx",
    "q", "x", "gq", "z", "f",
    "rr", "rrh",
]
PHONE2ID: Dict[str, int] = {p: i for i, p in enumerate(PHONES)}

# Telugu Unicode mapping to phone strings (deterministic, minimal).
# Independent vowels
INDEP_VOWELS = {
    "అ": ["a"],
    "ఆ": ["aa"],
    "ఇ": ["i"],
    "ఈ": ["ii"],
    "ఉ": ["u"],
    "ఊ": ["uu"],
    "ఋ": ["rr"],  # approximation in this phone set
    "ౠ": ["rr"],
    "ఎ": ["e"],
    "ఏ": ["ee"],
    "ఐ": ["ai"],
    "ఒ": ["o"],
    "ఓ": ["oo"],
    "ఔ": ["au"],
    "఍": ["ae"],
    "ఆఁ": ["aa"],
}

# Dependent vowel signs
VOWEL_SIGNS = {
    "ా": ["aa"],
    "ి": ["i"],
    "ీ": ["ii"],
    "ు": ["u"],
    "ూ": ["uu"],
    "ృ": ["rr"],
    "ౄ": ["rr"],
    "ె": ["e"],
    "ే": ["ee"],
    "ై": ["ai"],
    "ొ": ["o"],
    "ో": ["oo"],
    "ౌ": ["au"],
    "ૅ": ["ae"],
    "ॉ": ["ao"],
    "ౕ": [],
    "ౖ": ["ai"],
}

# Consonants (base form has inherent 'a')
CONSONANTS = {
    "క": ["k"],
    "ఖ": ["kh"],
    "గ": ["g"],
    "ఘ": ["gh"],
    "ఙ": ["ng"],
    "చ": ["c"],
    "ఛ": ["ch"],
    "జ": ["j"],
    "ఝ": ["jh"],
    "ఞ": ["nj"],
    "ట": ["tx"],
    "ఠ": ["txh"],
    "డ": ["dx"],
    "ఢ": ["dxh"],
    "ణ": ["nx"],
    "త": ["t"],
    "థ": ["th"],
    "ద": ["d"],
    "ధ": ["dh"],
    "న": ["n"],
    "ప": ["p"],
    "ఫ": ["ph"],
    "బ": ["b"],
    "భ": ["bh"],
    "మ": ["m"],
    "య": ["y"],
    "ర": ["r"],
    "ల": ["l"],
    "వ": ["w"],
    "శ": ["sh"],
    "ష": ["sx"],
    "స": ["s"],
    "హ": ["h"],
    "ళ": ["lx"],
    "ఱ": ["rx"],
    "క్ష": ["k", "sx"],  # common ligature if appears as single char sequence handled below
}

VIRAMA = "్"
ANUSVARA = "ం"
VISARGA = "ః"
CANDRABINDU = "ఁ"
NUKTA = "఼"

# Nukta combinations
NUKTA_MAP = {
    "క": ["q"],
    "ఖ": ["x"],
    "గ": ["gq"],
    "జ": ["z"],
    "డ": ["dx"],
    "ఢ": ["dxh"],
    "ఫ": ["f"],
}

PUNCT_MAP = {
    ",": ",",
    ".": ".",
    "?": "?",
    "!": "!",
    "।": ".",
    "॥": ".",
    ";": ",",
    ":": ",",
}

WHITESPACE_RE = re.compile(r"\s+")
DIGIT_RE = re.compile(r"[0-9\u0C66-\u0C6F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def validate_text(text: str) -> None:
    if not text or not text.strip():
        raise ValueError("Please enter Telugu text.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long. Maximum {MAX_TEXT_CHARS} characters.")
    if DIGIT_RE.search(text):
        raise ValueError(
            "Digits are not supported by this model. Please write numbers, dates, and amounts in Telugu words."
        )
    if LATIN_RE.search(text):
        raise ValueError(
            "Latin letters are not supported for this Telugu model. Please use Telugu script."
        )


def text_to_phones(text: str) -> List[str]:
    """Minimal deterministic Telugu G2P for the model's phone set.

    This is intentionally conservative and raises on unsupported characters.
    """
    text = normalize_text(text)
    validate_text(text)

    phones: List[str] = ["<bos>"]
    i = 0
    chars = list(text)
    n = len(chars)

    while i < n:
        ch = chars[i]

        # whitespace -> word boundary
        if ch.isspace():
            if phones and phones[-1] not in ("<bos>", "_"):
                phones.append("_")
            i += 1
            continue

        # punctuation
        if ch in PUNCT_MAP:
            p = PUNCT_MAP[ch]
            if phones and phones[-1] != p:
                # remove trailing word boundary before punctuation
                if phones[-1] == "_":
                    phones.pop()
                phones.append(p)
            i += 1
            continue

        # ignore standalone combining marks that shouldn't appear alone
        if ch in (VIRAMA, NUKTA):
            i += 1
            continue

        # independent vowels
        if ch in INDEP_VOWELS:
            phones.extend(INDEP_VOWELS[ch])
            i += 1
            continue

        # consonant
        if ch in CONSONANTS:
            cons = CONSONANTS[ch]
            i += 1
            # nukta
            if i < n and chars[i] == NUKTA:
                cons = NUKTA_MAP.get(ch, cons)
                i += 1

            # conjunct: consonant + virama + consonant ...
            # handle inherent 'a' and vowel signs
            vowel = ["a"]  # inherent vowel
            has_virama = False

            if i < n and chars[i] == VIRAMA:
                has_virama = True
                i += 1
                # if followed by consonant, it's a conjunct: emit consonant only
                if i < n and chars[i] in CONSONANTS:
                    phones.extend(cons)
                    # loop continues; next consonant will be processed
                    continue
                else:
                    # word-final or explicit halant
                    vowel = []

            # vowel sign
            if i < n and chars[i] in VOWEL_SIGNS:
                vowel = VOWEL_SIGNS[chars[i]]
                i += 1

            phones.extend(cons)
            phones.extend(vowel)

            # anusvara / visarga / candrabindu after vowel
            while i < n and chars[i] in (ANUSVARA, VISARGA, CANDRABINDU):
                if chars[i] == ANUSVARA:
                    phones.append("~")  # nasal marker; model has ~
                elif chars[i] == CANDRABINDU:
                    phones.append("~")
                elif chars[i] == VISARGA:
                    phones.append("h")
                i += 1
            continue

        # anusvara/visarga/candrabindu standalone (after vowel char)
        if ch == ANUSVARA or ch == CANDRABINDU:
            phones.append("~")
            i += 1
            continue
        if ch == VISARGA:
            phones.append("h")
            i += 1
            continue

        # unsupported character
        raise ValueError(
            f"Unsupported character for this Telugu model: {ch!r}. "
            "Please use standard Telugu script and punctuation."
        )

    # cleanup trailing boundary
    if phones and phones[-1] == "_":
        phones.pop()
    if not phones or phones == ["<bos>"]:
        raise ValueError("No speakable Telugu text found.")
    phones.append("<eos>")
    return phones


def phones_to_ids(phones: List[str]) -> np.ndarray:
    ids = []
    for p in phones:
        if p not in PHONE2ID:
            # skip unknown punctuation/symbols conservatively
            continue
        ids.append(PHONE2ID[p])
    if not ids:
        raise ValueError("Could not convert text to model tokens.")
    return np.array(ids, dtype=np.int64)


# -------------------------
# ONNX inference engine
# -------------------------


class VachikSpandaTTSEngine(TTSEngineBase):
    """Generic Vachik Spanda ONNX engine.

    Defaults preserve the existing Telugu behavior. Other Spanda models can be
    loaded by providing model_id/language_code and a compatible frontend.
    """

    language_code = "te-IN"
    engine_id = "spanda-onnx"

    def __init__(self, model_id: str = MODEL_ID, language_code: str = "te-IN", lazy: bool = True):
        self.model_id = model_id
        self.language_code = language_code
        self.sample_rate = SAMPLE_RATE
        self.model_dir = None
        self.encoder = None
        self.decoder = None
        self.conditioning = None
        self.vocoder_step = None
        self.cfg = None
        self.tok = None
        self.feat_sharpen = None
        self.max_token_frames = 200
        self.pause_floor = 5
        self.voice_id = 0
        self._loaded = False
        self.lock = threading.Lock()  # synthesis lock
        self._load_lock = threading.Lock()
        if not lazy:
            self.ensure_loaded()

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded)

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            _log_rss(f"before_load:{self.language_code}")
            self.model_dir = snapshot_download(self.model_id)
            self._load_sessions()
            self._load_meta()
            self._loaded = True
            _log_rss(f"after_load:{self.language_code}")

    def unload(self) -> bool:
        """Safely unload ONNX sessions and model metadata.

        Must not be called while synthesis holds self.lock. Callers should hold
        self.lock (or ensure no synthesis is running) before calling.
        Returns True if anything was unloaded.
        """
        if not self._loaded and self.encoder is None and self.cfg is None:
            return False
        _log_rss(f"before_unload:{self.language_code}")
        # Release ONNX sessions and associated references.
        self.encoder = None
        self.decoder = None
        self.conditioning = None
        self.vocoder_step = None
        self.cfg = None
        self.tok = None
        self.feat_sharpen = None
        self.model_dir = None
        self._loaded = False
        gc.collect()
        _log_rss(f"after_unload:{self.language_code}")
        return True

    def _load_sessions(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4))
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(
            os.path.join(self.model_dir, "encoder.onnx"), sess_options=opts, providers=providers
        )
        self.decoder = ort.InferenceSession(
            os.path.join(self.model_dir, "decoder.onnx"), sess_options=opts, providers=providers
        )
        self.conditioning = ort.InferenceSession(
            os.path.join(self.model_dir, "conditioning.onnx"), sess_options=opts, providers=providers
        )
        self.vocoder_step = ort.InferenceSession(
            os.path.join(self.model_dir, "vocoder_step.onnx"), sess_options=opts, providers=providers
        )

    def _load_meta(self) -> None:
        import json

        with open(os.path.join(self.model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        with open(os.path.join(self.model_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
            self.tok = json.load(f)
        self.sample_rate = int(self.cfg.get("sample_rate", SAMPLE_RATE))
        self.feat_sharpen = np.array(self.cfg.get("feat_sharpen", [0.0] * 20), dtype=np.float32)
        self.max_token_frames = int(self.cfg.get("architecture", {}).get("max_token_frames", 200))
        self.pause_floor = int(self.cfg.get("pause_floor", 5))
        self.voice_id = 0

    def _text_to_ids(self, text: str) -> np.ndarray:
        if self.language_code == "te-IN":
            phones = text_to_phones(text)
            return phones_to_ids(phones)
        if self.language_code == "hi-IN":
            from .g2p_hindi import hindi_text_to_ids

            return hindi_text_to_ids(text, max_chars=MAX_TEXT_CHARS)
        if self.language_code == "en-IN":
            from .g2p_english import english_text_to_ids

            ids, _phones = english_text_to_ids(text, max_chars=MAX_TEXT_CHARS)
            return ids
        raise ValueError(f"Unsupported language for Spanda engine: {self.language_code}")

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        self.ensure_loaded()
        if self.language_code == "te-IN":
            validate_text(text)
            token_ids = self._text_to_ids(text)
        elif self.language_code == "hi-IN":
            token_ids = self._text_to_ids(text)
        elif self.language_code == "en-IN":
            # Clear dependency check before loading/using model for English.
            if shutil.which("espeak-ng") is None:
                raise RuntimeError(
                    "English synthesis requires the 'espeak-ng' system package, but it was not found in PATH. "
                    "Install espeak-ng (e.g. apt-get install -y espeak-ng) and restart the application."
                )
            token_ids = self._text_to_ids(text)
        else:
            raise ValueError(f"Unsupported language for Spanda engine: {self.language_code}")
        with self.lock:
            # Ensure still loaded (may have been evicted/unloaded between check and lock).
            if not self._loaded:
                self.ensure_loaded()
            _log_rss(f"before_infer:{self.language_code}")
            audio = self._synthesize_ids(token_ids)
            _log_rss(f"after_infer:{self.language_code}")
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        # normalize to prevent clipping
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.99:
            audio = audio / peak * 0.95
        return audio, self.sample_rate

    def _synthesize_ids(self, token_ids: np.ndarray) -> np.ndarray:
        tokens = token_ids.reshape(1, -1).astype(np.int64)
        voice = np.array([self.voice_id], dtype=np.int64)
        lengths = np.array([tokens.shape[1]], dtype=np.int64)

        encoded, log_durations = self.encoder.run(
            None, {"tokens": tokens, "voice": voice, "lengths": lengths}
        )
        # encoded: [1, T, 256], log_durations: [1, T]
        durations = np.exp(log_durations[0]).astype(np.float32)
        durations = np.round(durations).astype(np.int32)
        durations = np.clip(durations, 1, self.max_token_frames)

        # enforce pause floor for punctuation tokens (same ids across Spanda tokenizers)
        punct_ids = {4, 5, 6, 7}
        for i, tid in enumerate(token_ids.tolist()):
            if tid in punct_ids:
                durations[i] = max(durations[i], self.pause_floor)

        total_frames = int(np.sum(durations))
        if total_frames <= 0:
            raise RuntimeError("Model produced zero-length audio.")

        # Expand encoded to frames: [1, frames, 256]
        enc = encoded[0]  # [T, 256]
        expanded_256 = np.repeat(enc, durations, axis=0).astype(np.float32)
        # extra 4 dims - zeros (conservative default; decoder projects them)
        extra4 = np.zeros((expanded_256.shape[0], 4), dtype=np.float32)
        expanded = np.concatenate([expanded_256, extra4], axis=1)[None, :, :]  # [1,F,260]

        features = self._run_decoder(expanded)
        features = self._apply_feat_sharpen(features)

        periods = self._estimate_periods(features)
        audio = self._run_vocoder(features, periods)
        return audio

    def _run_decoder(self, expanded: np.ndarray) -> np.ndarray:
        # expanded: [1, F, 260]
        F = expanded.shape[1]
        # initialize KV cache: 3 layers, [1,2,history,32]
        keys = [np.zeros((1, 2, 0, 32), dtype=np.float32) for _ in range(3)]
        vals = [np.zeros((1, 2, 0, 32), dtype=np.float32) for _ in range(3)]

        # Stepwise decoding with KV cache. This matches the model's streaming
        # design (attention_window=64) and avoids full-sequence cache mismatch.
        all_feats = []
        for pos in range(F):
            chunk = expanded[:, pos : pos + 1, :]
            feeds = {"expanded": chunk, "position": np.array(pos, dtype=np.int64)}
            for i in range(3):
                feeds[f"key{i}"] = keys[i]
                feeds[f"value{i}"] = vals[i]
            outs = self.decoder.run(None, feeds)
            all_feats.append(outs[0])
            for i in range(3):
                keys[i] = outs[1 + i * 2]
                vals[i] = outs[2 + i * 2]
        return np.concatenate(all_feats, axis=1)[0]

    def _apply_feat_sharpen(self, features: np.ndarray) -> np.ndarray:
        # features: [F,20], feat_sharpen: [20]
        if self.feat_sharpen.shape[0] != features.shape[1]:
            return features
        # Simple sharpening: blend toward local mean using sharpen factor
        f = features.copy()
        for d in range(f.shape[1]):
            s = float(self.feat_sharpen[d])
            if s > 0 and f.shape[0] > 2:
                kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
                pad = np.pad(f[:, d], (1, 1), mode="edge")
                smooth = kernel[0] * pad[:-2] + kernel[1] * pad[1:-1] + kernel[2] * pad[2:]
                f[:, d] = f[:, d] + s * (f[:, d] - smooth)
        return f

    def _estimate_periods(self, features: np.ndarray) -> np.ndarray:
        """Derive pitch periods from decoder features using the FARGAN formula.

        Reference: Opus dnn/fargan.c fargan_period() and dnn/freq.h NB_BANDS=18.
        period = floor(0.5 + 256 / 2^(features[NB_BANDS] + 1.5)), clamped to [32,255].
        """
        nb_bands = 18
        if features.shape[1] <= nb_bands:
            return np.full((1, features.shape[0]), 80, dtype=np.int64)
        pfeat = features[:, nb_bands].astype(np.float64)
        periods = np.floor(0.5 + 256.0 / np.power(2.0, pfeat + 1.5)).astype(np.int64)
        periods = np.clip(periods, 32, 255)
        return periods.reshape(1, -1)

    def _run_vocoder(self, features: np.ndarray, periods: np.ndarray) -> np.ndarray:
        # features: [F,20], periods: [1,F]
        feats = features.astype(np.float32)[None, :, :]  # [1,F,20]
        cond = self.conditioning.run(None, {"features": feats, "periods": periods.astype(np.int64)})[0]
        # cond: [1, F, 320]
        B, F, C = cond.shape
        steps_per_frame = C // 80  # 4
        total_steps = F * steps_per_frame

        memory = np.zeros((1, 256), dtype=np.float32)
        gru1 = np.zeros((1, 160), dtype=np.float32)
        gru2 = np.zeros((1, 128), dtype=np.float32)
        gru3 = np.zeros((1, 128), dtype=np.float32)
        frame_state = np.zeros((1, 164), dtype=np.float32)

        audio_chunks = []
        # FARGAN uses previous frame's period for subframe synthesis, then updates.
        last_period = int(periods[0, 0]) if F > 0 else 80
        for step in range(total_steps):
            frame_idx = step // steps_per_frame
            sub = step % steps_per_frame
            c = cond[:, frame_idx, sub * 80 : (sub + 1) * 80].astype(np.float32)
            p = np.array([last_period], dtype=np.int64)
            outs = self.vocoder_step.run(
                None,
                {
                    "conditioning": c,
                    "period": p,
                    "memory": memory,
                    "gru1": gru1,
                    "gru2": gru2,
                    "gru3": gru3,
                    "frame_state": frame_state,
                },
            )
            excitation, memory, gru1, gru2, gru3, frame_state = outs
            audio_chunks.append(excitation.reshape(-1))
            if sub == steps_per_frame - 1:
                last_period = int(periods[0, frame_idx])

        audio = np.concatenate(audio_chunks).astype(np.float32)
        return audio


# -------------------------
# Bounded LRU engine cache
# -------------------------

_ENGINE = None
_ENGINE_LOCK = threading.Lock()
_ENGINES: "OrderedDict[str, VachikSpandaTTSEngine]" = OrderedDict()
_ENGINES_LOCK = threading.RLock()


def _max_loaded_engines() -> int:
    try:
        return max(1, int(os.environ.get("VAANIX_MAX_LOADED_ENGINES", str(MAX_LOADED_ENGINES))))
    except Exception:
        return 1


def loaded_engine_codes() -> List[str]:
    with _ENGINES_LOCK:
        return list(_ENGINES.keys())


def loaded_engine_count() -> int:
    with _ENGINES_LOCK:
        return len(_ENGINES)


def get_engine() -> VachikSpandaTTSEngine:
    """Backward-compatible Telugu engine getter."""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = get_engine_for_language("te-IN")
    return _ENGINE


def _evict_if_needed(exclude: Optional[str] = None) -> List[VachikSpandaTTSEngine]:
    """Evict least-recently-used engines until under capacity.

    Removes victims from cache under cache lock and returns them. Actual unload
    happens outside cache lock to avoid blocking cache operations while waiting
    for an engine synthesis lock.
    """
    victims: List[VachikSpandaTTSEngine] = []
    max_engines = _max_loaded_engines()
    with _ENGINES_LOCK:
        # Evict LRU engines (front of OrderedDict) until capacity satisfied.
        while len(_ENGINES) > max_engines:
            victim_code = None
            for code in list(_ENGINES.keys()):
                if code == exclude:
                    continue
                victim_code = code
                break
            if victim_code is None:
                break
            victim = _ENGINES.pop(victim_code)
            victims.append(victim)
    return victims


def _unload_victims(victims: List[VachikSpandaTTSEngine]) -> None:
    for victim in victims:
        # Wait for any in-flight synthesis to complete before unloading.
        with victim.lock:
            victim.unload()


def unload_engine(language_code: str) -> bool:
    """Unload and remove a specific engine from cache. Returns True if found."""
    global _ENGINE
    victim = None
    with _ENGINES_LOCK:
        victim = _ENGINES.pop(language_code, None)
        if language_code == "te-IN":
            _ENGINE = None
    if victim is None:
        return False
    _unload_victims([victim])
    return True


def clear_engine_cache(unload: bool = True) -> None:
    """Clear engine cache. Optionally unload evicted engines safely."""
    global _ENGINE
    victims: List[VachikSpandaTTSEngine] = []
    with _ENGINES_LOCK:
        victims = list(_ENGINES.values())
        _ENGINES.clear()
        _ENGINE = None
    if unload:
        _unload_victims(victims)


def get_engine_for_language(language_code: str) -> VachikSpandaTTSEngine:
    from .language_registry import get_language

    if language_code not in SUPPORTED_LANGUAGE_CODES:
        raise ValueError(f"Unsupported language code: {language_code}")
    lang = get_language(language_code)
    victims: List[VachikSpandaTTSEngine] = []
    with _ENGINES_LOCK:
        engine = _ENGINES.get(language_code)
        if engine is None:
            engine = VachikSpandaTTSEngine(
                model_id=lang.model_id, language_code=language_code, lazy=True
            )
            _ENGINES[language_code] = engine
        # mark most recently used
        _ENGINES.move_to_end(language_code)
        # evict others if needed
        victims = _evict_if_needed(exclude=language_code)
    if victims:
        _unload_victims(victims)
    return engine


def synthesize_to_wav(text: str, output_path: str, language_code: str = "te-IN") -> Tuple[str, int]:
    import soundfile as sf
    from .language_registry import get_language, is_runtime_supported

    language_code = (language_code or DEFAULT_LANGUAGE_CODE).strip()
    if language_code not in SUPPORTED_LANGUAGE_CODES:
        raise ValueError(
            f"Unsupported language code: {language_code}. Supported: {', '.join(SUPPORTED_LANGUAGE_CODES)}"
        )
    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter text to generate speech.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long. Maximum {MAX_TEXT_CHARS} characters.")
    lang = get_language(language_code)
    if not is_runtime_supported(language_code):
        raise ValueError(
            f"{lang.name} ({lang.code}) is not yet verified for runtime synthesis. "
            "Model availability/inference must be verified before enabling it."
        )

    engine = get_engine_for_language(language_code)
    try:
        audio, sr = engine.synthesize(text)
    except Exception:
        # Caller/app handles temp cleanup; re-raise with original error type.
        raise
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, sr, subtype="PCM_16")
    return str(out), sr


DEFAULT_LANGUAGE_CODE = "te-IN"
