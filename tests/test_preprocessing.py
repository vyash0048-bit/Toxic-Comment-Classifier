import numpy as np
from src.ToxicCommentClassifier.utils.text_utils import LABELS, clean_text, find_optimal_thresholds


def test_labels_definition():
    assert LABELS == [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]


def test_clean_text_urls_newlines_and_whitespace():
    raw = "Check THIS\nout:\nhttps://example.com/foo?bar=1   and www.test.org/abc !!"
    assert clean_text(raw) == "check this out: URL and URL !!"
    assert clean_text("Visit www.test.org/abc!!") == "visit URL"


def test_clean_text_empty_and_nan():
    assert clean_text("") == "unknown"
    assert clean_text("   \n\t  ") == "unknown"
    assert clean_text(None) == "unknown"
    assert clean_text(np.nan) == "unknown"


def test_find_optimal_thresholds_returns_all_labels():
    y_true = np.array([
        [1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
    ])
    y_prob = np.array([
        [0.8, 0.1, 0.7, 0.1, 0.2, 0.1],
        [0.2, 0.1, 0.1, 0.1, 0.1, 0.1],
        [0.9, 0.6, 0.8, 0.2, 0.7, 0.2],
        [0.3, 0.2, 0.2, 0.4, 0.1, 0.35],
    ])
    thresholds = find_optimal_thresholds(y_true, y_prob)
    assert set(thresholds.keys()) == set(LABELS)
    for val in thresholds.values():
        assert isinstance(val, float)
        assert 0.10 <= val <= 0.90
