# PotholeVision

AI-powered road pothole detection using deep learning and computer vision to identify potholes in road images and support automated road-condition monitoring.

## Overview

Potholes are a major concern for road safety, vehicle maintenance, and transportation infrastructure, and monitoring them manually across large road networks is time-consuming and inefficient. PotholeVision explores how AI can help. It uses models such as YOLOv8 and VGG16 to analyze road images and identify pothole-related patterns, with the aim of reducing manual inspection effort and contributing to safer, better-maintained roads.

## Features

- Detects potholes in road images using YOLOv8
- VGG16-based verification to reduce false positives
- GPS location tagging for detected potholes
- Automated CSV/CSV output with detection details
- Interactive web app with Streamlit
- Map visualization of pothole locations

## Tech Stack

- **Model**: YOLOv8 (detection) + VGG16 (verification)
- **Framework**: PyTorch, Ultralytics
- **Web App**: Streamlit
- **Image Processing**: OpenCV
- **Mapping**: Folium for GeoJSON visualization
- **CLI**: Click for command-line interface

## Installation

```bash
git clone https://github.com/yourusername/PotholeVision.git
cd PotholeVision
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

## Quick Start

Train on your dataset:
```bash
potholevision fetch-data
potholevision prepare-rdd2022 data/raw/RDD2022_India data/raw/RDD2022_Czech --out data/rdd2022_pothole
potholevision train-detector --data data/rdd2022_pothole/data.yaml --epochs 50
potholevision train-verifier --data data/rdd2022_pothole --epochs 5
```

Evaluate and detect:
```bash
potholevision eval-detector --weights models/detector.pt --data data/rdd2022_pothole/data.yaml
potholevision detect my_road_video.mp4 --gps my_gps_track.gpx --out results/
```

Run the web app:
```bash
streamlit run app/streamlit_app.py
```

## Datasets Used

- **RDD2022**: Multi-national road damage dataset (CC BY-SA 4.0)
- **IVCNZ**: Pothole dataset with 1,243 images (MIT license)
- Custom training on local road footage

## Project Structure

```
PotholeVision/
├── data/                 # Dataset files (gitignored)
├── src/
│   ├── cli.py           # Command-line interface
│   ├── data/
│   │   ├── prepare.py   # Dataset preparation utilities
│   │   └── fetch.py     # Download datasets and weights
│   ├── model/
│   │   ├── detector.py  # YOLO detection module
│   │   └── verifier.py  # VGG16 verification module
│   └── pipeline.py      # Full detection pipeline
├── app/
│   └── streamlit_app.py # Web interface
├── tests/               # Unit tests
├── models/              # Model weights (gitignored)
└── README.md
```

## Results

Initial training on IVCNZ dataset (3 epochs, CPU):
- Precision: 0.62
- Recall: 0.46
- mAP@50: 0.51
- mAP@50-95: 0.23

## Recognition

3rd Prize at Tamil Nadu BJP Cell Hackathon

## License

AGPL-3.0 (due to Ultralytics dependency)

## Contributing

See CONTRIBUTING.md for development setup and contribution guidelines.