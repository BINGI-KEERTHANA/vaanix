import unittest

from src.tts_engine import (
    MAX_TEXT_CHARS,
    normalize_text,
    phones_to_ids,
    text_to_phones,
    validate_text,
)


class TestTeluguNormalizationValidation(unittest.TestCase):
    def test_normalize_text_collapses_whitespace_and_punct(self):
        # normalize_text currently strips/collapses whitespace and normalizes quotes/dashes.
        self.assertEqual("నమస్కారం.", normalize_text("  నమస్కారం.  "))
        self.assertEqual("అ , ఆ.", normalize_text("అ  ,   ఆ."))

    def test_validate_rejects_empty_digits_latin_unsupported(self):
        with self.assertRaises(ValueError):
            validate_text("")
        with self.assertRaises(ValueError):
            validate_text("123")
        with self.assertRaises(ValueError):
            validate_text("hello")
        with self.assertRaises(ValueError):
            validate_text("a" * (MAX_TEXT_CHARS + 1))

    def test_validate_accepts_telugu(self):
        validate_text("నమస్కారం.")


class TestTeluguG2PTokenization(unittest.TestCase):
    def test_known_sentence_g2p_and_ids(self):
        text = "నమస్కారం."
        phones = text_to_phones(text)
        self.assertEqual(phones[0], "<bos>")
        self.assertEqual(phones[-1], "<eos>")
        self.assertIn(".", phones)
        ids = phones_to_ids(phones)
        self.assertGreater(len(ids), 3)
        self.assertEqual(ids.dtype.name, "int64")


if __name__ == "__main__":
    unittest.main()
