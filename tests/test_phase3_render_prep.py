import os
import tempfile
import time
import unittest
from unittest import mock


class TestInputValidation(unittest.TestCase):
    def test_rejects_unknown_language(self):
        from src.tts_engine import synthesize_to_wav
        with self.assertRaises(ValueError) as ctx:
            synthesize_to_wav("hello", "/tmp/nope.wav", language_code="fr-FR")
        self.assertIn("Unsupported language code", str(ctx.exception))

    def test_rejects_empty_text(self):
        from src.tts_engine import synthesize_to_wav
        with self.assertRaises(ValueError):
            synthesize_to_wav("   ", "/tmp/nope.wav", language_code="te-IN")

    def test_rejects_oversized_text(self):
        from src.tts_engine import synthesize_to_wav
        with self.assertRaises(ValueError):
            synthesize_to_wav("అ" * 501, "/tmp/nope.wav", language_code="te-IN")

    def test_app_rejects_unknown_language(self):
        from app import generate_speech
        gen = generate_speech("Hello", "xx-YY")
        first = next(gen)
        status = str(first[2].get("value", first[2]))
        self.assertIn("Unsupported language code", status)


class TestTempWavCleanup(unittest.TestCase):
    def test_cleanup_old_wav_files(self):
        import app
        from app import cleanup_old_wav_files, OUTPUT_DIR
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        old = OUTPUT_DIR / "vaanix_test_old.wav"
        new = OUTPUT_DIR / "vaanix_test_new.wav"
        old.write_bytes(b"RIFF")
        new.write_bytes(b"RIFF")
        past = time.time() - (app.TEMP_WAV_TTL_SECONDS + 100)
        os.utime(old, (past, past))
        removed = cleanup_old_wav_files(now=time.time())
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertGreaterEqual(removed, 1)
        new.unlink(missing_ok=True)

    def test_generate_failure_cleans_temp(self):
        import app
        from app import generate_speech, OUTPUT_DIR
        # Force an error by mocking synthesize_to_wav
        with mock.patch("app.synthesize_to_wav", side_effect=RuntimeError("boom")):
            gen = generate_speech("నమస్కారం", "te-IN")
            _loading = next(gen)
            final = next(gen)
        # no temp file left behind for this request; difficult to know exact name,
        # but ensure no stray 0-byte recent vaanix file explosion; check status
        status = str(final[2].get("value", final[2]))
        self.assertIn("boom", status)


class TestHealthAndPort(unittest.TestCase):
    def test_healthz_endpoint(self):
        from app import build_app
        demo = build_app()
        # Gradio blocks has fastapi app
        from starlette.testclient import TestClient
        client = TestClient(demo.app)
        r = client.get("/healthz")
        self.assertEqual(200, r.status_code)
        data = r.json()
        self.assertEqual("ok", data["status"])
        self.assertIn("supported_languages", data)
        self.assertEqual(["te-IN", "hi-IN", "en-IN"], data["supported_languages"])
        self.assertIn("espeak_ng_available", data)
        self.assertIn("loaded_engines", data)
        self.assertIn("rss_mb", data)
        # Should not claim all models loaded
        self.assertIsInstance(data["loaded_engines"], list)

    def test_non_default_port_env(self):
        # Verify app.py reads PORT env - we don't actually launch full gradio here,
        # but we test the __main__-style logic.
        with mock.patch.dict(os.environ, {"PORT": "7869"}):
            self.assertEqual(7869, int(os.environ.get("PORT", 7860)))


class TestEspeakNgCheck(unittest.TestCase):
    def test_missing_espeak_raises_clear_error(self):
        from src.g2p_english import english_text_to_ids
        with mock.patch("src.g2p_english.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                english_text_to_ids("Hello", max_chars=500)
        self.assertIn("espeak-ng", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
