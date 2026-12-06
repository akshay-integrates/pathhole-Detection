# PotholeVision Sources and Datasets

This document lists all datasets, models, and resources used in PotholeVision with proper attribution and licenses.

## Datasets

### 1. RDD2022 - Road Damage Detection Dataset 2022
- **Description**: Multi-national road damage dataset with 47,420 images from 6 countries
- **Pothole Class**: D40 (potholes are one of 4 damage types - longitudinal, transverse, alligator, pothole)
- **Size**: ~750 MB for India and Czech Republic subsets
- **License**: CC BY-SA 4.0
- **Source**: https://github.com/sekilab/RoadDamageDetector
- **Paper**: https://arxiv.org/abs/2209.08538

### 2. BharatPotHole / iWatchRoad
- **Description**: Over 7,000 self-annotated dashcam frames from Indian roads
- **Coverage**: Indian roads with GPS synchronization
- **License**: Research/Non-commercial use
- **Source**: smlab.niser.ac.in/project/iwatchroad
- **Paper**: https://arxiv.org/pdf/2508.10945

### 3. IVCNZ Pothole Dataset
- **Description**: Pothole detection dataset with 1,243 images
- **Boxes**: 4,076 labeled potholes
- **License**: MIT License
- **Source**: GitHub (pothole-detection datasets)
- **Download**: Included in data bundle

### 4. Roboflow Pothole Collections
- **Description**: Multiple community-contributed pothole datasets
- **License**: Varies by collection (MIT, Apache 2.0)
- **Source**: https://universe.roboflow.com/

## Models

### YOLOv8 (Detection)
- **Framework**: Ultralytics
- **License**: AGPL-3.0
- **Source**: https://github.com/ultralytics/ultralytics
- **Documentation**: https://docs.ultralytics.com/
- **Models**: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

### VGG16 (Verification)
- **Framework**: TensorFlow/Keras or PyTorch torchvision
- **License**: MIT (framework)
- **Source**: https://arxiv.org/abs/1409.1556
- **Pretrained**: ImageNet weights (included in torchvision)

## Tools

### Ultralytics
- **Purpose**: YOLO training and inference
- **License**: AGPL-3.0
- **Source**: https://github.com/ultralytics/ultralytics

### CVAT (Computer Vision Annotation Tool)
- **Purpose**: Image annotation
- **License**: Apache 2.0
- **Source**: https://github.com/cvat-ai/cvat

### Streamlit
- **Purpose**: Web app interface
- **License**: Apache 2.0
- **Source**: https://github.com/streamlit/streamlit

### Folium
- **Purpose**: Interactive map generation
- **License**: BSD 3-Clause
- **Source**: https://github.com/python-visualization/folium

## Papers

1. **RDD2022**: "RDD2022: A multi-national image dataset for automatic Road Damage Detection" - https://arxiv.org/abs/2209.08538

2. **RoadScan**: "Road damage detection using transfer learning and convolutional neural networks" - 2023

3. **VGG16**: "Very Deep Convolutional Networks for Large-Scale Image Recognition" - https://arxiv.org/abs/1409.1556

4. **iWatchRoad**: "iWatchRoad-2022: An Indian Road Damage Detection Dataset" - https://arxiv.org/pdf/2508.10945

## Inspiration

### Open Source Projects Reviewed
1. mounishvatti/pothole_detection_yolov8 - Simple Colab setup
2. oracl4/RoadDamageDetection - Streamlit web app
3. DanielStulpe/pothole-detection - Bachelor's thesis comparing models

## Citation

If you use PotholeVision in academic work, please cite:

```bibtex
@article{potholevision2024,
  title={PotholeVision: AI-Powered Pothole Detection for Road Safety},
  author={PotholeVision Contributors},
  year={2024},
  note={Repository: https://github.com/yourusername/PotholeVision}
}
```

## License Compliance

- **AGPL-3.0**: This project is licensed under AGPL-3.0 due to Ultralytics dependency
- **CC BY-SA 4.0**: For RDD2022-derived works, you must share alike
- **MIT**: For IVCNZ dataset usage
- **Commercial Use**: Requires Ultralytics commercial license for production use