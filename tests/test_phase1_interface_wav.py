import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.tts_interface import TTSEngineBase
from src.tts_engine import VachikSpandaTTSEngine, get_engine, synthesize_to_wav


MODEL_CACHED = Path(
    "/home/bingi/.cache/huggingface/hub/models--viswamaicoe--vachik-spanda-telugu-callcentre-5M/snapshots"
).exists()


class TestEngineInterface(unittest.TestCase):
    def test_telugu_engine_implements_interface(self):
        self.assertTrue(issubclass(VachikSpandaTTSEngine, TTSEngineBase))
        # class-level attrs
        self.assertEqual("te-IN", VachikSpandaTTSEngine.language_code)
        self.assertEqual("spanda-onnx", VachikSpandaTTSEngine.engine_id)


@unittest.skipUnless(MODEL_CACHED, "Telugu Spanda model not cached locally; skipping real inference test")
class TestWavOutput(unittest.TestCase):
    def test_synthesize_to_wav_format(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "test.wav")
            path, sr = synthesize_to_wav("నమస్కారం.", out)
            self.assertEqual(out, path)
            self.assertEqual(16000, sr)
            info = sf.info(path)
            self.assertEqual(16000, info.samplerate)
            self.assertEqual(1, info.channels)
            self.assertEqual("PCM_16", info.subtype)
            audio, sr2 = sf.read(path, dtype="float32")
            self.assertEqual(16000, sr2)
            self.assertGreater(len(audio), 0)
            self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)


if __name__ == "__main__":
    unittest.main()
