#!/usr/bin/env python3
"""Streamlit app for PotholeVision."""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile
import pandas as pd

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.detector import Detector
from src.model.verifier import Verifier
from src.pipeline import DetectionPipeline


def main():
    st.set_page_config(
        page_title="PotholeVision",
        page_icon="🛠️",
        layout="wide"
    )

    st.title("🛠️ PotholeVision")
    st.markdown("AI-powered pothole detection for road condition monitoring")

    # Initialize models
    if 'detector' not in st.session_state:
        st.session_state.detector = None
    if 'verifier' not in st.session_state:
        st.session_state.verifier = None

    # File upload section
    st.subheader("Upload Road Image/Video")

    uploaded_file = st.file_uploader(
        "Choose a road image or video file",
        type=['jpg', 'jpeg', 'png', 'mp4', 'avi', 'mov'],
        accept_multiple_files=False
    )

    detector_path = st.text_input(
        "Detector weights path",
        value="models/detector.pt",
        help="Path to trained YOLO detector weights"
    )

    verifier_path = st.text_input(
        "Verifier weights path (optional)",
        value="",
        help="Path to VGG16 verifier weights (leave empty to skip verification)"
    )

    confidence = st.slider(
        "Confidence threshold",
        0.0, 1.0, 0.25, 0.05
    )

    if uploaded_file and st.button("Detect Potholes"):
        # Create temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / uploaded_file.name

            # Save uploaded file
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Load models if weights provided
            detector = Detector(weights_path=detector_path) if Path(detector_path).exists() else Detector()
            verifier = Verifier() if verifier_path and Path(verifier_path).exists() else None

            # Process file
            st.info("Processing...")
            results = detect_potholes(detector, verifier, str(temp_path), confidence)

            # Display results
            if results:
                st.success(f"Found {len(results)} potential potholes")

                # Show image with detections
                st.image(results['image'], caption="Detection Results", use_column_width=True)

                # Show results table
                df = pd.DataFrame(results['detections'])
                st.dataframe(df, use_container_width=True)

                # Summary stats
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Detections", len(results['detections']))
                with col2:
                    verified = sum(1 for d in results['detections'] if d.get('verified', False))
                    st.metric("Verified", verified)
                with col3:
                    avg_conf = np.mean([d['confidence'] for d in results['detections']])
                    st.metric("Avg Confidence", f"{avg_conf:.2f}")

    # Model info section
    st.sidebar.header("Model Info")
    st.sidebar.markdown("""
    **Detector:** YOLOv8
    **Verifier:** VGG16 (optional)
    **Output:** CSV, Map, Summary
    """)

    st.sidebar.info("Upload an image or video of a road surface. The model will detect and highlight potholes.")


def detect_potholes(detector, verifier, image_path, confidence):
    """Run detection on an image."""
    results = detector.predict(image_path, conf=confidence)

    detections = []
    for result in results:
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())

            # Get crop for verification
            img = cv2.imread(image_path)
            x1, y1, x2, y2 = map(int, xyxy)
            crop = img[y1:y2, x1:x2]

            detection = {
                'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2),
                'confidence': conf,
                'verified': False,
                'verification_score': 0.0
            }

            if verifier and crop is not None:
                verify_score = verifier.verify_crop(crop)
                detection['verification_score'] = verify_score
                detection['verified'] = verify_score > 0.5

            detections.append(detection)

    # Create annotated image
    annotated = result.plot() if results else None

    return {
        'image': annotated,
        'detections': detections
    }


if __name__ == "__main__":
    main()