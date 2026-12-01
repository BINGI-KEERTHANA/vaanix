import os
import threading
import time
import unittest
from unittest import mock

import numpy as np


class TestEngineCacheBoundedLRU(unittest.TestCase):
    def setUp(self):
        from src import tts_engine
        self.tts_engine = tts_engine
        self.RealEngine = tts_engine.VachikSpandaTTSEngine
        self._old_max = os.environ.get("VAANIX_MAX_LOADED_ENGINES")
        os.environ["VAANIX_MAX_LOADED_ENGINES"] = "1"
        tts_engine.clear_engine_cache(unload=True)

    def tearDown(self):
        self.tts_engine.clear_engine_cache(unload=True)
        if self._old_max is None:
            os.environ.pop("VAANIX_MAX_LOADED_ENGINES", None)
        else:
            os.environ["VAANIX_MAX_LOADED_ENGINES"] = self._old_max

    def _fake_engine(self, lang):
        eng = self.RealEngine.__new__(self.RealEngine)
        eng.model_id = f"fake/{lang}"
        eng.language_code = lang
        eng.sample_rate = 16000
        eng.model_dir = "/tmp/fake"
        eng.encoder = object()
        eng.decoder = object()
        eng.conditioning = object()
        eng.vocoder_step = object()
        eng.cfg = {"sample_rate": 16000}
        eng.tok = {}
        eng.feat_sharpen = np.zeros(20, dtype=np.float32)
        eng.max_token_frames = 200
        eng.pause_floor = 5
        eng.voice_id = 0
        eng._loaded = True
        eng.lock = threading.Lock()
        eng._load_lock = threading.Lock()
        return eng

    def test_cache_eviction_and_unload_reload(self):
        te = self.tts_engine
        # Inject fake engines into cache to avoid real model loads
        with te._ENGINES_LOCK:
            te._ENGINES.clear()
            te._ENGINES["te-IN"] = self._fake_engine("te-IN")
            te._ENGINES.move_to_end("te-IN")
        self.assertEqual(["te-IN"], te.loaded_engine_codes())

        # Getting hi-IN should evict te-IN when max=1
        with mock.patch.object(te, "VachikSpandaTTSEngine", side_effect=lambda **kw: self._fake_engine(kw.get("language_code","hi-IN"))):
            eng_hi = te.get_engine_for_language("hi-IN")
        self.assertEqual("hi-IN", eng_hi.language_code)
        self.assertEqual(["hi-IN"], te.loaded_engine_codes())
        # evicted engine should be unloaded
        self.assertFalse(te._ENGINES.get("te-IN") is not None)

        # Reload te-IN (will evict hi-IN)
        with mock.patch.object(te, "VachikSpandaTTSEngine", side_effect=lambda **kw: self._fake_engine(kw.get("language_code","te-IN"))):
            eng_te = te.get_engine_for_language("te-IN")
        self.assertEqual(["te-IN"], te.loaded_engine_codes())
        self.assertTrue(eng_te.is_loaded)

    def test_unload_waits_for_synthesis(self):
        te = self.tts_engine
        eng = self._fake_engine("te-IN")
        events = []

        def slow_synth(token_ids):
            events.append("synth_start")
            time.sleep(0.3)
            events.append("synth_end")
            return np.zeros(1600, dtype=np.float32)

        eng._synthesize_ids = slow_synth
        eng.ensure_loaded = lambda: None
        eng._text_to_ids = lambda text: np.array([1,2,3], dtype=np.int64)

        # Put into cache
        with te._ENGINES_LOCK:
            te._ENGINES.clear()
            te._ENGINES["te-IN"] = eng

        results = {}

        def run_synth():
            audio, sr = eng.synthesize("నమస్కారం")
            results["sr"] = sr
            results["len"] = len(audio)

        t = threading.Thread(target=run_synth)
        t.start()
        time.sleep(0.05)  # ensure synth has acquired lock
        self.assertIn("synth_start", events)
        self.assertNotIn("synth_end", events)

        t0 = time.time()
        te.unload_engine("te-IN")
        elapsed = time.time() - t0
        t.join(timeout=5)

        self.assertIn("synth_end", events)
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertFalse(eng.is_loaded)
        self.assertEqual(16000, results["sr"])


if __name__ == "__main__":
    unittest.main()
