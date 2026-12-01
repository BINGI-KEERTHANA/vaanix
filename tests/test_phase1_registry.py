import unittest

from src.language_registry import (
    DEFAULT_LANGUAGE_CODE,
    get_language,
    get_default_language,
    is_runtime_supported,
    list_languages,
    list_verified_languages,
)


class TestLanguageRegistry(unittest.TestCase):
    def test_phase1_languages_present(self):
        codes = {lang.code for lang in list_languages()}
        self.assertEqual({"te-IN", "hi-IN", "en-IN"}, codes)

    def test_default_language_is_telugu_verified(self):
        self.assertEqual("te-IN", DEFAULT_LANGUAGE_CODE)
        lang = get_default_language()
        self.assertEqual("te-IN", lang.code)
        self.assertTrue(lang.inference_verified)
        self.assertTrue(is_runtime_supported("te-IN"))

    def test_phase2_languages_verified(self):
        hi = get_language("hi-IN")
        en = get_language("en-IN")
        self.assertTrue(is_runtime_supported("hi-IN"))
        self.assertTrue(is_runtime_supported("en-IN"))
        self.assertTrue(hi.inference_verified)
        self.assertTrue(en.inference_verified)
        self.assertEqual("verified", hi.status)
        self.assertEqual("verified", en.status)

    def test_verified_list_contains_phase2_languages(self):
        codes = {lang.code for lang in list_verified_languages()}
        self.assertEqual({"te-IN", "hi-IN", "en-IN"}, codes)


if __name__ == "__main__":
    unittest.main()
