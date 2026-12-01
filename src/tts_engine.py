"""Real ONNX inference for viswamaicoe/vachik-spanda-telugu-callcentre-5M.

This loads the official ONNX model files from Hugging Face and runs inference
with numpy + onnxruntime (CPU). The text front-end is a minimal deterministic
Telugu grapheme-to-phone mapper for the model's documented phone set.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

from .config import MAX_TEXT_CHARS, MODEL_ID, OUTPUT_DIR, SAMPLE_RATE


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


class VachikSpandaTTSEngine:
    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.sample_rate = SAMPLE_RATE
        self.model_dir = snapshot_download(model_id)
        self._load_sessions()
        self._load_meta()
        self.lock = threading.Lock()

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

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        validate_text(text)
        phones = text_to_phones(text)
        token_ids = phones_to_ids(phones)
        with self.lock:
            audio = self._synthesize_ids(token_ids)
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

        # enforce pause floor for punctuation tokens
        for i, tid in enumerate(token_ids.tolist()):
            p = PHONES[tid] if 0 <= tid < len(PHONES) else ""
            if p in (",", ".", "?", "!"):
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

        # Run in chunks for efficiency; decoder supports position + cache.
        # We'll process the whole sequence at once if possible; some ONNX exports
        # expect incremental. Try full-sequence first.
        try:
            feeds = {"expanded": expanded, "position": np.array(0, dtype=np.int64)}
            for i in range(3):
                feeds[f"key{i}"] = keys[i]
                feeds[f"value{i}"] = vals[i]
            outs = self.decoder.run(None, feeds)
            features = outs[0]  # [1,F,20]
            return features[0]
        except Exception:
            # Fallback: step by step
            all_feats = []
            pos = 0
            step = 1
            while pos < F:
                chunk = expanded[:, pos : pos + step, :]
                feeds = {"expanded": chunk, "position": np.array(pos, dtype=np.int64)}
                for i in range(3):
                    feeds[f"key{i}"] = keys[i]
                    feeds[f"value{i}"] = vals[i]
                outs = self.decoder.run(None, feeds)
                all_feats.append(outs[0])
                for i in range(3):
                    keys[i] = outs[1 + i * 2]
                    vals[i] = outs[2 + i * 2]
                pos += step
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
        # Heuristic pitch periods for conditioning/vocoder. Range ~40-224.
        # Use feature energy/variation as a rough proxy; default to 80 for voiced.
        F = features.shape[0]
        energy = np.mean(np.abs(features[:, : min(5, features.shape[1])]), axis=1)
        # Normalize energy to 0..1
        emax = float(np.max(energy)) if F else 1.0
        if emax < 1e-6:
            emax = 1.0
        en = energy / emax
        # Map to period range: higher energy -> slightly lower period (higher pitch)
        periods = (120 - 40 * en).astype(np.int64)
        periods = np.clip(periods, 40, 223)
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
        for step in range(total_steps):
            frame_idx = step // steps_per_frame
            sub = step % steps_per_frame
            c = cond[:, frame_idx, sub * 80 : (sub + 1) * 80].astype(np.float32)
            p = np.array([int(periods[0, frame_idx])], dtype=np.int64)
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

        audio = np.concatenate(audio_chunks).astype(np.float32)
        return audio


# Singleton engine
_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> VachikSpandaTTSEngine:
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = VachikSpandaTTSEngine(MODEL_ID)
    return _ENGINE


def synthesize_to_wav(text: str, output_path: str) -> Tuple[str, int]:
    import soundfile as sf

    engine = get_engine()
    audio, sr = engine.synthesize(text)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, sr, subtype="PCM_16")
    return str(out), sr
