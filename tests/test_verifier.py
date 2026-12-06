"""Tests for the verifier module."""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.verifier import Verifier, PotholeVerifier


def test_verifier_init():
    """Test verifier initialization."""
    ver = Verifier()
    assert ver is not None


def test_verifier_verify():
    """Test verifier on sample crop."""
    ver = PotholeVerifier()

    # Create a test image (simulating a pothole-like pattern)
    test_crop = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)

    score = ver.verify(test_crop)
    assert 0.0 <= score <= 1.0


def test_verifier_empty_input():
    """Test verifier with empty input."""
    ver = PotholeVerifier()
    score = ver.verify(None)
    assert score == 0.0


def test_verifier_with_empty_array():
    """Test verifier with empty numpy array."""
    ver = PotholeVerifier()
    score = ver.verify(np.array([]))
    assert score == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])