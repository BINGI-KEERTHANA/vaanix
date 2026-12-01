import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.g2p_hindi import normalize_hindi_text, text_to_phones_hindi, validate_hindi_text
from src.g2p_english import normalize_english_text, text_to_phones_english, validate_english_text
from src.tts_engine import VachikSpandaTTSEngine, synthesize_to_wav
from src.language_registry import get_language, is_runtime_supported


def _model_cached(model_id):
    # Hugging Face cache layout
    safe = "models--" + model_id.replace("/", "--")
    p = Path.home() / ".cache" / "huggingface" / "hub" / safe / "snapshots"
    return p.exists() and any(p.iterdir())


HI_CACHED = _model_cached("viswamaicoe/vachik-spanda-hindi-5M")
EN_CACHED = _model_cached("viswamaicoe/vachik-spanda-english-5M")
TE_CACHED = _model_cached("viswamaicoe/vachik-spanda-telugu-callcentre-5M")


class TestHindiFrontend(unittest.TestCase):
    def test_normalize_and_validate(self):
        self.assertEqual("नमस्ते।", normalize_hindi_text("  नमस्ते।  "))
        validate_hindi_text("नमस्ते।")
        with self.assertRaises(ValueError):
            validate_hindi_text("")
        with self.assertRaises(ValueError):
            validate_hindi_text("123")
        with self.assertRaises(ValueError):
            validate_hindi_text("Hello")

    def test_g2p_produces_tokens(self):
        phones = text_to_phones_hindi("नमस्ते।")
        self.assertEqual("<bos>", phones[0])
        self.assertEqual("<eos>", phones[-1])
        self.assertIn(".", phones)
        self.assertGreater(len(phones), 3)


class TestEnglishFrontend(unittest.TestCase):
    def test_normalize_and_validate(self):
        self.assertEqual("Hello.", normalize_english_text("  Hello.  "))
        validate_english_text("Hello world.")
        with self.assertRaises(ValueError):
            validate_english_text("")
        with self.assertRaises(ValueError):
            validate_english_text("123")
        with self.assertRaises(ValueError):
            validate_english_text("नमस्ते")

    def test_g2p_produces_tokens(self):
        phones = text_to_phones_english("Hello, how are you?")
        self.assertEqual("<bos>", phones[0])
        self.assertEqual("<eos>", phones[-1])
        self.assertGreater(len(phones), 5)


@unittest.skipUnless(HI_CACHED, "Hindi model not cached")
class TestHindiInference(unittest.TestCase):
    def test_hindi_synthesize_wav(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "hi.wav")
            path, sr = synthesize_to_wav("नमस्ते, आप कैसे हैं?", out, language_code="hi-IN")
            self.assertEqual(16000, sr)
            info = sf.info(path)
            self.assertEqual(16000, info.samplerate)
            self.assertEqual(1, info.channels)
            self.assertEqual("PCM_16", info.subtype)
            audio, _ = sf.read(path, dtype="float32")
            self.assertGreater(np.sqrt(np.mean(audio**2)), 0.001)


@unittest.skipUnless(EN_CACHED, "English model not cached")
class TestEnglishInference(unittest.TestCase):
    def test_english_synthesize_wav(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "en.wav")
            path, sr = synthesize_to_wav("Hello, how are you today?", out, language_code="en-IN")
            self.assertEqual(16000, sr)
            info = sf.info(path)
            self.assertEqual(16000, info.samplerate)
            self.assertEqual(1, info.channels)
            self.assertEqual("PCM_16", info.subtype)
            audio, _ = sf.read(path, dtype="float32")
            self.assertGreater(np.sqrt(np.mean(audio**2)), 0.001)


@unittest.skipUnless(TE_CACHED and HI_CACHED and EN_CACHED, "All three models not cached")
class TestLanguageSwitching(unittest.TestCase):
    def test_switch_between_all_three(self):
        with tempfile.TemporaryDirectory() as td:
            cases = [
                ("te-IN", "నమస్కారం.", "te.wav"),
                ("hi-IN", "नमस्ते।", "hi.wav"),
                ("en-IN", "Hello.", "en.wav"),
                ("te-IN", "మీరు ఎలా ఉన్నారు?", "te2.wav"),
            ]
            for lang, text, name in cases:
                out = os.path.join(td, name)
                path, sr = synthesize_to_wav(text, out, language_code=lang)
                info = sf.info(path)
                self.assertEqual(16000, info.samplerate)
                self.assertEqual(1, info.channels)
                self.assertEqual("PCM_16", info.subtype)
                self.assertGreater(info.duration, 0.1)


class TestRegistryVerified(unittest.TestCase):
    def test_all_three_verified(self):
        for code in ["te-IN", "hi-IN", "en-IN"]:
            self.assertTrue(is_runtime_supported(code))
            lang = get_language(code)
            self.assertTrue(lang.inference_verified)
            self.assertEqual("verified", lang.status)


if __name__ == "__main__":
    unittest.main()
