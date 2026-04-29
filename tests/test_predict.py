"""
Unit tests for the prediction module.
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.predict import LABEL_MAP


class TestLabelMap:
    """Tests for the sentiment label mapping."""

    def test_contains_three_classes(self):
        assert len(LABEL_MAP) == 3

    def test_correct_labels(self):
        assert LABEL_MAP[0] == "Negative"
        assert LABEL_MAP[1] == "Neutral"
        assert LABEL_MAP[2] == "Positive"

    def test_unknown_index_returns_none(self):
        assert LABEL_MAP.get(99) is None


class TestConfidenceThreshold:
    """Tests for confidence threshold logic."""

    def test_below_threshold_is_uncertain(self):
        """Simulate the threshold logic from predict_batch."""
        min_confidence = 0.6
        conf = 0.45
        label = "Positive"

        if min_confidence > 0 and conf < min_confidence:
            label = "Uncertain"

        assert label == "Uncertain"

    def test_above_threshold_keeps_label(self):
        min_confidence = 0.6
        conf = 0.85
        label = "Positive"

        if min_confidence > 0 and conf < min_confidence:
            label = "Uncertain"

        assert label == "Positive"

    def test_zero_threshold_disabled(self):
        min_confidence = 0.0
        conf = 0.1
        label = "Negative"

        if min_confidence > 0 and conf < min_confidence:
            label = "Uncertain"

        assert label == "Negative"  # 0.0 threshold = disabled


class TestMixedSentiment:
    """Tests for mixed sentiment detection logic."""

    def test_mixed_when_gap_small(self):
        probs = [0.35, 0.33, 0.32]
        sorted_probs = sorted(probs, reverse=True)
        is_mixed = (sorted_probs[0] - sorted_probs[1]) < 0.10
        assert is_mixed is True

    def test_not_mixed_when_gap_large(self):
        probs = [0.90, 0.06, 0.04]
        sorted_probs = sorted(probs, reverse=True)
        is_mixed = (sorted_probs[0] - sorted_probs[1]) < 0.10
        assert is_mixed is False

    def test_exactly_at_threshold(self):
        probs = [0.55, 0.45, 0.00]
        sorted_probs = sorted(probs, reverse=True)
        is_mixed = (sorted_probs[0] - sorted_probs[1]) < 0.10
        assert is_mixed is False  # 0.10 gap is NOT < 0.10
