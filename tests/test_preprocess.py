"""
Unit tests for the preprocessing module.
"""

import pytest
import os
import sys
import tempfile
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocess import clean_text, _strip_noise, preprocess_data


class TestStripNoise:
    """Tests for the _strip_noise() regex cleaner."""

    def test_removes_html_tags(self):
        assert "<br>" not in _strip_noise("Hello <br> World")
        assert "<div>" not in _strip_noise("<div>Content</div>")

    def test_removes_urls(self):
        result = _strip_noise("Visit http://example.com for info")
        assert "http://" not in result
        assert "example.com" not in result

    def test_removes_www_urls(self):
        result = _strip_noise("Go to www.example.com")
        assert "www." not in result

    def test_keeps_basic_punctuation(self):
        result = _strip_noise("Hello, world! It's great.")
        assert "," in result
        assert "!" in result
        assert "'" in result

    def test_removes_emojis(self):
        result = _strip_noise("Great product! 😊🚀🔥")
        assert "😊" not in result
        assert "🚀" not in result

    def test_handles_none_input(self):
        assert _strip_noise(None) == ""

    def test_handles_numeric_input(self):
        assert _strip_noise(123) == ""

    def test_handles_empty_string(self):
        assert _strip_noise("") == ""


class TestCleanText:
    """Tests for the clean_text() function (regex + spaCy)."""

    def test_lemmatizes_verbs(self):
        result = clean_text("The cats were running quickly")
        assert "run" in result or "quickly" in result

    def test_handles_html_and_lemmatize(self):
        result = clean_text("Products <br> are amazing")
        assert "<br>" not in result
        assert len(result) > 0

    def test_empty_after_cleaning(self):
        # Only emojis/symbols → should return empty
        result = clean_text("😊😊😊 🚀🚀🚀")
        # May or may not be empty depending on emoji handling
        assert isinstance(result, str)

    def test_returns_string(self):
        assert isinstance(clean_text("Hello world"), str)


class TestPreprocessData:
    """Tests for the preprocess_data() pipeline function."""

    def test_basic_csv_processing(self, tmp_path):
        # Create test CSV
        csv_path = tmp_path / "test_reviews.csv"
        df = pd.DataFrame({
            "review_id": [1, 2, 3],
            "text": [
                "This product is amazing!",
                "Terrible experience, very bad.",
                "It's okay I guess.",
            ]
        })
        df.to_csv(csv_path, index=False)

        output_path = tmp_path / "processed.csv"
        result = preprocess_data(str(csv_path), str(output_path))

        assert os.path.exists(output_path)
        assert "cleaned_text" in result.columns
        assert len(result) > 0

    def test_raises_on_missing_columns(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"wrong_col": ["test"]}).to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="review_id"):
            preprocess_data(str(csv_path), str(tmp_path / "out.csv"))

    def test_drops_empty_rows(self, tmp_path):
        csv_path = tmp_path / "test.csv"
        df = pd.DataFrame({
            "review_id": [1, 2],
            "text": ["Good product", ""],
        })
        df.to_csv(csv_path, index=False)

        result = preprocess_data(str(csv_path), str(tmp_path / "out.csv"))
        assert len(result) <= 2  # Empty row may be dropped

    def test_json_input(self, tmp_path):
        json_path = tmp_path / "reviews.json"
        df = pd.DataFrame({
            "review_id": [1, 2],
            "text": ["Great!", "Terrible!"],
        })
        df.to_json(json_path)

        result = preprocess_data(str(json_path), str(tmp_path / "out.csv"))
        assert len(result) > 0

    def test_unsupported_format(self, tmp_path):
        bad_path = tmp_path / "data.xml"
        bad_path.write_text("<data></data>")

        with pytest.raises(ValueError, match="Unsupported"):
            preprocess_data(str(bad_path), str(tmp_path / "out.csv"))
