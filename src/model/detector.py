"""YOLO-based pothole detector."""

from pathlib import Path
from typing import Dict, Any, Optional
import torch
from ultralytics import YOLO


class Detector:
    """YOLOv8-based pothole detection."""

    def __init__(self, weights_path: Optional[str] = None):
        """Initialize the detector.

        Args:
            weights_path: Path to pretrained YOLO weights. If None, downloads YOLOv8n.
        """
        if weights_path:
            self.model = YOLO(weights_path)
        else:
            self.model = YOLO("yolov8n.pt")  # Download pretrained

    def train(self, data: str, epochs: int = 50, imgsz: int = 640,
              batch: int = 16, device: str = "cpu") -> Dict[str, Any]:
        """Train the detector.

        Args:
            data: Path to dataset YAML file
            epochs: Number of training epochs
            imgsz: Training image size
            batch: Batch size
            device: Device to use (cpu, cuda)

        Returns:
            Training results dictionary
        """
        results = self.model.train(
            data=data,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project="runs",
            name="detector"
        )
        return results

    def evaluate(self, data: str, split: str = "val",
                 device: str = "cpu") -> Dict[str, Any]:
        """Evaluate the detector.

        Args:
            data: Path to dataset YAML file
            split: Dataset split to evaluate
            device: Device to use

        Returns:
            Evaluation metrics
        """
        results = self.model.val(data=data, split=split, device=device)
        return results

    def predict(self, source: str, conf: float = 0.25) -> Any:
        """Run prediction on an image or video.

        Args:
            source: Path to image or video
            conf: Confidence threshold

        Returns:
            YOLO prediction results
        """
        return self.model(source, conf=conf)

    def save(self, path: str):
        """Save model weights."""
        self.model.export(format="onnx", path=path)