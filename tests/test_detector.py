"""Tests for the detector module."""

import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.detector import Detector


def test_detector_init():
    """Test detector initialization."""
    det = Detector()
    assert det is not None
    assert det.model is not None


def test_detector_predict():
    """Test detector prediction on sample image."""
    # Create a simple test image
    test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    temp_path = Path("/tmp/test_img.jpg")
    cv2 = __import__('cv2')
    cv2.imwrite(str(temp_path), test_img)

    det = Detector()
    results = det.predict(str(temp_path), conf=0.1)

    assert results is not None
    assert len(results) > 0

    # Cleanup
    temp_path.unlink()


def test_detector_model_structure():
    """Test model structure is loaded correctly."""
    det = Detector()
    model = det.model

    # Check model has expected attributes
    assert hasattr(model, 'predict')
    assert hasattr(model, 'train')
    assert hasattr(model, 'val')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])