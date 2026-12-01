"""Deterministic Hindi (Devanagari) grapheme-to-phone mapper for Vachik Spanda.

Uses the same 65-phone inventory as the Vachik Spanda Hindi model tokenizer.
This is a minimal deterministic frontend; unsupported characters are rejected.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

from .tts_engine import PUNCT_MAP, PHONE2ID, phones_to_ids

# Devanagari Unicode blocks
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
DIGIT_RE = re.compile(r"[0-9\u0966-\u096F]")
LATIN_RE = re.compile(r"[A-Za-z]")

# Vowels
INDEP_VOWELS = {
    "अ": ["a"], "आ": ["aa"], "इ": ["i"], "ई": ["ii"], "उ": ["u"], "ऊ": ["uu"],
    "ऋ": ["r", "i"], "ॠ": ["r", "ii"],
    "ऌ": ["l", "i"], "ॡ": ["l", "ii"],
    "ए": ["ee"], "ऐ": ["ai"], "ओ": ["oo"], "औ": ["au"],
    "ऑ": ["ao"], "ऍ": ["ae"], "ॲ": ["ae"],
}

MATRA_TO_VOWEL = {
    "ा": ["aa"], "ि": ["i"], "ी": ["ii"], "ु": ["u"], "ू": ["uu"],
    "ृ": ["r", "i"], "ॄ": ["r", "ii"],
    "ॢ": ["l", "i"], "ॣ": ["l", "ii"],
    "े": ["ee"], "ै": ["ai"], "ो": ["oo"], "ौ": ["au"],
    "ॉ": ["ao"], "ॅ": ["ae"],
}

HALANT = "्"
NUKTA = "़"
ANUSVARA = "ं"
VISARGA = "ः"
CHANDRABINDU = "ँ"

# Consonants base mapping
CONSONANTS = {
    "क": ["k"], "ख": ["kh"], "ग": ["g"], "घ": ["gh"], "ङ": ["ng"],
    "च": ["c"], "छ": ["ch"], "ज": ["j"], "झ": ["jh"], "ञ": ["nj"],
    "ट": ["tx"], "ठ": ["txh"], "ड": ["dx"], "ढ": ["dxh"], "ण": ["nx"],
    "त": ["t"], "थ": ["th"], "द": ["d"], "ध": ["dh"], "न": ["n"],
    "प": ["p"], "फ": ["ph"], "ब": ["b"], "भ": ["bh"], "म": ["m"],
    "य": ["y"], "र": ["r"], "ल": ["l"], "व": ["w"],
    "श": ["sh"], "ष": ["sx"], "स": ["s"], "ह": ["h"],
    "ळ": ["lx"],
    # nukta forms handled separately
}

NUKTA_CONSONANTS = {
    ("क", NUKTA): ["q"],
    ("ख", NUKTA): ["x"],
    ("ग", NUKTA): ["gq"],
    ("ज", NUKTA): ["z"],
    ("ड", NUKTA): ["dx"],  # ड़ - approximate
    ("ढ", NUKTA): ["dxh"], # ढ़ - approximate
    ("फ", NUKTA): ["f"],
    ("य", NUKTA): ["y"],
}

SIGNS = {ANUSVARA, VISARGA, CHANDRABINDU, NUKTA}
MATRA_SET = set(MATRA_TO_VOWEL.keys())
VOWEL_SET = set(INDEP_VOWELS.keys())
CONSONANT_SET = set(CONSONANTS.keys())


def normalize_hindi_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text).strip()
    return unicodedata.normalize("NFC", text)


def validate_hindi_text(text: str, max_chars: int = 500) -> None:
    if not text or not text.strip():
        raise ValueError("Please enter Hindi text.")
    if len(text) > max_chars:
        raise ValueError(f"Text is too long. Maximum {max_chars} characters.")
    if DIGIT_RE.search(text):
        raise ValueError("Digits are not supported by this model. Please write numbers in Hindi words.")
    if LATIN_RE.search(text):
        raise ValueError("Latin letters are not supported for this Hindi model. Please use Devanagari script.")
    if not DEVANAGARI_RE.search(text):
        raise ValueError("No Hindi (Devanagari) text found.")


def _is_consonant(ch: str) -> bool:
    return ch in CONSONANT_SET


def text_to_phones_hindi(text: str) -> List[str]:
    text = normalize_hindi_text(text)
    # keep punctuation mapping similar to Telugu engine
    chars = list(text)
    i = 0
    n = len(chars)
    phones: List[str] = ["<bos>"]

    while i < n:
        ch = chars[i]

        if ch.isspace():
            if phones and phones[-1] != "_" and phones[-1] != "<bos>":
                phones.append("_")
            i += 1
            continue

        if ch in PUNCT_MAP:
            mapped = PUNCT_MAP[ch]
            if mapped in PHONE2ID:
                if phones and phones[-1] == "_":
                    phones.pop()
                phones.append(mapped)
            i += 1
            continue

        if ch in VOWEL_SET:
            phones.extend(INDEP_VOWELS[ch])
            i += 1
            # following signs
            while i < n and chars[i] in (ANUSVARA, VISARGA, CHANDRABINDU):
                s = chars[i]
                if s in (ANUSVARA, CHANDRABINDU):
                    phones.append("~")
                elif s == VISARGA:
                    phones.append("h")
                i += 1
            continue

        if _is_consonant(ch):
            cons = ch
            i += 1
            # nukta
            if i < n and chars[i] == NUKTA:
                key = (cons, NUKTA)
                cons_phones = NUKTA_CONSONANTS.get(key, CONSONANTS.get(cons, []))
                i += 1
            else:
                cons_phones = CONSONANTS.get(cons, [])

            # conjuncts: (halant + consonant)+
            conjunct = [cons_phones]
            while i < n and chars[i] == HALANT and i + 1 < n and _is_consonant(chars[i + 1]):
                i += 1  # skip halant
                next_cons = chars[i]
                i += 1
                if i < n and chars[i] == NUKTA:
                    key = (next_cons, NUKTA)
                    conjunct.append(NUKTA_CONSONANTS.get(key, CONSONANTS.get(next_cons, [])))
                    i += 1
                else:
                    conjunct.append(CONSONANTS.get(next_cons, []))

            # explicit halant at end of cluster
            has_halant = False
            if i < n and chars[i] == HALANT:
                has_halant = True
                i += 1

            # matra
            matra_phones = None
            if i < n and chars[i] in MATRA_SET:
                matra_phones = MATRA_TO_VOWEL[chars[i]]
                i += 1

            # emit consonant cluster
            for cp in conjunct:
                phones.extend(cp)

            # inherent schwa unless halant or matra
            if matra_phones is not None:
                phones.extend(matra_phones)
            elif not has_halant:
                phones.append("a")

            # signs
            while i < n and chars[i] in (ANUSVARA, VISARGA, CHANDRABINDU):
                s = chars[i]
                if s in (ANUSVARA, CHANDRABINDU):
                    phones.append("~")
                elif s == VISARGA:
                    phones.append("h")
                i += 1
            continue

        if ch in (ANUSVARA, CHANDRABINDU):
            phones.append("~")
            i += 1
            continue
        if ch == VISARGA:
            phones.append("h")
            i += 1
            continue

        # ignore zero-width chars already removed; unknown chars
        if unicodedata.category(ch).startswith("M"):
            i += 1
            continue

        raise ValueError(
            f"Unsupported character for this Hindi model: {ch!r}. "
            "Please use standard Devanagari script and punctuation."
        )

    if phones and phones[-1] == "_":
        phones.pop()
    if not phones or phones == ["<bos>"]:
        raise ValueError("No speakable Hindi text found.")
    phones.append("<eos>")
    return phones


def hindi_text_to_ids(text: str, max_chars: int = 500):
    validate_hindi_text(text, max_chars=max_chars)
    phones = text_to_phones_hindi(text)
    return phones_to_ids(phones)
