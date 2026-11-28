import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from text_utils import clean_text, extract_headline_stats  # noqa: E402


class TestTextUtils(unittest.TestCase):
    def test_removes_urls_and_lowercases(self):
        text = "Breaking News https://example.com/story and www.news.org!"
        self.assertEqual(clean_text(text), "breaking news and")

    def test_removes_punctuation_and_digit_tokens(self):
        text = "Market rises 15% in Q3, beating 2026 estimates!"
        self.assertEqual(clean_text(text), "market rises in beating estimates")

    def test_filters_custom_stopwords(self):
        text = "The quick brown fox jumps over the lazy dog"
        result = clean_text(text, stop_words={"the", "over"})
        self.assertEqual(result, "quick brown fox jumps lazy dog")

    def test_extract_headline_stats(self):
        stats = extract_headline_stats("The market surges 10% today!", stop_words={"the"})
        self.assertEqual(stats["char_count"], 28)
        self.assertEqual(stats["raw_word_count"], 5)
        self.assertEqual(stats["cleaned_token_count"], 3)


if __name__ == "__main__":
    unittest.main()
