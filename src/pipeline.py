"""Detection pipeline for pothole detection."""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

from .model.detector import Detector
from .model.verifier import Verifier


class DetectionPipeline:
    """Full pipeline for pothole detection with GPS tagging."""

    def __init__(self, detector_path: str, verifier_path: Optional[str] = None,
                 gps_path: Optional[str] = None, start_epoch: Optional[int] = None):
        """Initialize the pipeline.

        Args:
            detector_path: Path to trained YOLO detector weights
            verifier_path: Path to VGG16 verifier weights (optional)
            gps_path: Path to GPX file with GPS track (optional)
            start_epoch: Recording start time as Unix epoch (optional)
        """
        self.detector = Detector(weights_path=detector_path)
        self.verifier = Verifier() if verifier_path else None
        self.gps_data = self._load_gps(gps_path) if gps_path else None
        self.start_epoch = start_epoch

    def _load_gps(self, gps_path: str) -> Dict[int, tuple]:
        """Load GPS track and create timestamp -> (lat, lon) mapping."""
        import gpxpy
        timestamps = {}
        with open(gps_path, 'r') as f:
            gpx = gpxpy.parse(f)
        for track in gpx.tracks:
            for segment in track.segments:
                for point in segment.points:
                    ts = int(point.time.timestamp()) if point.time else 0
                    timestamps[ts] = (point.latitude, point.longitude)
        return timestamps

    def _get_gps_for_frame(self, frame_epoch: int) -> tuple:
        """Get GPS coordinates for a given frame timestamp."""
        if not self.gps_data or not self.start_epoch:
            return (None, None)

        frame_offset = frame_epoch - self.start_epoch
        # Find closest GPS point
        closest_ts = min(self.gps_data.keys()) + frame_offset
        return self.gps_data.get(closest_ts, (None, None))

    def _extract_crop(self, image: np.ndarray, box: list) -> np.ndarray:
        """Extract a crop from the image based on bounding box."""
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        return image[y1:y2, x1:x2]

    def run(self, input_path: str, output_dir: str = "outputs", conf: float = 0.25):
        """Run the full detection pipeline.

        Args:
            input_path: Path to image, video, or folder
            output_dir: Output directory for results
            conf: Confidence threshold
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results_data = []

        # Determine input type
        input_file = Path(input_path)
        if input_file.is_file():
            if input_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                self._process_image(input_path, output_path, results_data, conf)
            elif input_file.suffix.lower() in ['.mp4', '.avi', '.mov']:
                self._process_video(input_path, output_path, results_data, conf)
        else:
            self._process_folder(input_path, output_path, results_data, conf)

        # Save results
        if results_data:
            df = pd.DataFrame(results_data)
            df.to_csv(output_path / "detections.csv", index=False)

            # Create map
            self._create_map(df, output_path)

            # Create summary
            summary = {
                "total_detections": len(results_data),
                "verified_detections": sum(1 for r in results_data if r.get("verified", False)),
                "locations": list(set((r["latitude"], r["longitude"]) for r in results_data))
            }
            with open(output_path / "summary.json", "w") as f:
                json.dump(summary, f, indent=2)

    def _process_image(self, img_path: str, output_path: Path,
                       results: List[Dict], conf: float):
        """Process a single image."""
        image = cv2.imread(img_path)
        results_yolo = self.detector.predict(img_path, conf=conf)

        for result in results_yolo:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, xyxy)
                confidence = float(box.conf[0].cpu().numpy())

                crop = self._extract_crop(image, [x1, y1, x2, y2])

                result_entry = {
                    "image": Path(img_path).name,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": confidence,
                    "verified": False,
                    "verification_score": 0.0,
                    "combined_confidence": confidence,
                    "latitude": None, "longitude": None
                }

                if self.verifier:
                    verify_score = self.verifier.verify_crop(crop)
                    result_entry["verification_score"] = verify_score
                    result_entry["combined_confidence"] = confidence * verify_score
                    result_entry["verified"] = verify_score > 0.5

                results.append(result_entry)

        # Save annotated image
        annotated = results_yolo[0].plot() if results_yolo else image
        cv2.imwrite(str(output_path / f"annotated_{Path(img_path).name}"), annotated)

    def _process_video(self, video_path: str, output_path: Path,
                       results: List[Dict], conf: float):
        """Process a video file."""
        import time
        from datetime import datetime

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_epoch_start = self.start_epoch or int(time.time())

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results_yolo = self.detector.predict(frame, conf=conf)

            frame_time = frame_epoch_start + int(frame_idx / fps)

            for result in results_yolo:
                for box in result.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)
                    confidence = float(box.conf[0].cpu().numpy())

                    crop = self._extract_crop(frame, [x1, y1, x2, y2])

                    result_entry = {
                        "frame": frame_idx,
                        "timestamp": frame_time,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "confidence": confidence,
                        "verified": False,
                        "verification_score": 0.0,
                        "combined_confidence": confidence,
                        "latitude": None, "longitude": None
                    }

                    if self.gps_data:
                        lat, lon = self._get_gps_for_frame(frame_time)
                        result_entry["latitude"] = lat
                        result_entry["longitude"] = lon

                    if self.verifier:
                        verify_score = self.verifier.verify_crop(crop)
                        result_entry["verification_score"] = verify_score
                        result_entry["combined_confidence"] = confidence * verify_score
                        result_entry["verified"] = verify_score > 0.5

                    results.append(result_entry)

            frame_idx += 1

            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...")

        cap.release()

    def _process_folder(self, folder_path: str, output_path: Path,
                        results: List[Dict], conf: float):
        """Process all images in a folder."""
        for img_file in Path(folder_path).glob("*.[jp][pn]g"):
            self._process_image(str(img_file), output_path, results, conf)

    def _create_map(self, df: pd.DataFrame, output_path: Path):
        """Create an interactive map of detections."""
        try:
            import folium

            locations = df.dropna(subset=['latitude', 'longitude'])
            if len(locations) > 0:
                m = folium.Map(
                    location=[locations['latitude'].mean(), locations['longitude'].mean()],
                    zoom_start=13
                )

                for _, row in locations.iterrows():
                    popup = f"Confidence: {row['combined_confidence']:.2f}"
                    if row.get('verified'):
                        popup += " ✓ Verified"
                    folium.Marker(
                        [row['latitude'], row['longitude']],
                        popup=popup,
                        icon=folium.Icon(color='orange' if not row.get('verified') else 'green')
                    ).add_to(m)

                m.save(str(output_path / "map.html"))
        except ImportError:
            print("Folium not installed. Install with: pip install folium")