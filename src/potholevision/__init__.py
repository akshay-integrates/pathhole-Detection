"""PotholeVision package - AI-powered pothole detection."""

__version__ = "0.1.0"
__author__ = "PotholeVision Team"

from .model.detector import Detector
from .model.verifier import Verifier
from .pipeline import DetectionPipeline

__all__ = ["Detector", "Verifier", "DetectionPipeline", "__version__"]