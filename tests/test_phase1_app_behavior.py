import os
import unittest
from pathlib import Path

MODEL_CACHED = Path(
    "/home/bingi/.cache/huggingface/hub/models--viswamaicoe--vachik-spanda-telugu-callcentre-5M/snapshots"
).exists()


def _upd_value(u):
    # gr.update() returns dict-like Update in Gradio
    if isinstance(u, dict):
        return u.get("value", None)
    return getattr(u, "value", None)


@unittest.skipUnless(MODEL_CACHED, "Telugu Spanda model not cached locally; skipping app behavior test")
class TestAudioGenerationDownloadBehavior(unittest.TestCase):
    def test_generate_speech_returns_same_wav_for_audio_and_download(self):
        from app import generate_speech

        gen = generate_speech("నమస్కారం.", "te-IN")
        # first yield is loading
        loading = next(gen)
        self.assertEqual(4, len(loading))
        # final yield
        final = None
        for item in gen:
            final = item
        self.assertIsNotNone(final)
        audio_upd, dl_upd, status_upd, btn_upd = final
        audio_path = _upd_value(audio_upd)
        dl_path = _upd_value(dl_upd)
        self.assertTrue(audio_path)
        self.assertEqual(audio_path, dl_path)
        self.assertTrue(os.path.exists(audio_path))
        self.assertTrue(audio_path.endswith(".wav"))
        status = _upd_value(status_upd)
        self.assertIn("Audio ready", str(status))

    def test_unsupported_language_blocked(self):
        from app import generate_speech

        gen = generate_speech("Hello", "xx-XX")
        first = next(gen)
        audio_upd, dl_upd, status_upd, btn_upd = first
        self.assertIsNone(_upd_value(audio_upd))
        self.assertIsNone(_upd_value(dl_upd))
        status = str(_upd_value(status_upd))
        self.assertIn("Unsupported language code", status)

        from src.tts_engine import synthesize_to_wav
        with self.assertRaises(Exception):
            # directly call with invalid code
            synthesize_to_wav("hello", "/tmp/should_not_exist.wav", language_code="fr-FR")


if __name__ == "__main__":
    unittest.main()
