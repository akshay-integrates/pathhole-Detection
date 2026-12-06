# PotholeVision Steps to Get Started

This guide walks you through setting up and running PotholeVision on your own machine.

## Prerequisites

1. **Python 3.8+** installed
2. **Git** installed
3. **A GitHub account** for version control
4. **Optional: GPU** for faster training (or use free Colab/Kaggle)

## Step 1: Clone and Set Up Locally

```bash
git clone https://github.com/yourusername/PotholeVision.git
cd PotholeVision
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

## Step 2: Get the Datasets

### Option A: Use IVCNZ Dataset (Quick Start - ~165 MB)

This is the fastest way to get started:
```bash
potholevision fetch-data --only ivcnz yolov8n
```

### Option B: Full Datasets (For Best Results)

You'll need to manually download:

1. **RDD2022 Dataset** (~750 MB for India+Czech)
   - Download from: https://github.com/sekilab/RoadDamageDetector
   - Extract to: `data/raw/RDD2022_India` and `data/raw/RDD2022_Czech`

2. **BharatPotHole Dataset** (~50 MB)
   - Download from: smlab.niser.ac.in/project/iwatchroad
   - Extract to: `data/raw/BharatPotHole`

3. **YOLO Pretrained Weights**
   ```bash
   potholevision fetch-data --only yolov8n yolov8s
   ```

## Step 3: Prepare the Dataset

Convert your downloaded datasets to YOLO format:
```bash
potholevision prepare-rdd2022 data/raw/RDD2022_India data/raw/RDD2022_Czech --out data/rdd2022_pothole
```

## Step 4: Train the Model

### Train on Colab (Recommended - Free GPU)

1. Open https://colab.research.google.com/
2. Runtime → Change runtime type → T4 GPU
3. Run these cells:

```python
# Install
!git clone https://github.com/yourusername/PotholeVision.git
%cd PotholeVision
!pip install -e . -q

# Download data
!potholevision fetch-data
!potholevision prepare-rdd2022 data/raw/RDD2022_India data/raw/RDD2022_Czech --out data/rdd2022_pothole
```

```python
# Train detector
!potholevision train-detector --data data/rdd2022_pothole/data.yaml --epochs 50 --device 0
```

```python
# Train verifier
!potholevision train-verifier --data data/rdd2022_pothole --epochs 5 --device 0
```

4. Download models from `/content/PotholeVision/models/`

### Or Train Locally (Slower, needs GPU)

```bash
potholevision train-detector --data data/rdd2022_pothole/data.yaml --epochs 50 --device 0
potholevision train-verifier --data data/rdd2022_pothole --epochs 5 --device 0
```

## Step 5: Evaluate Your Model

```bash
potholevision eval-detector --weights models/detector.pt --data data/rdd2022_pothole/data.yaml --split val
```

## Step 6: Run Detection

### On a Single Image
```bash
potholevision detect image.jpg --detector models/detector.pt --out results/
```

### On a Video
```bash
potholevision detect road_video.mp4 --gps gps_track.gpx --start-epoch 1700000000 --out results/
```

## Step 7: Run the Web App

```bash
streamlit run app/streamlit_app.py
```

## Step 8: Push to GitHub

```bash
git add .
git commit -m "Add trained model and results"
git push origin main
```

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size: `--batch 8`
- Use smaller model: `--model yolov8n.pt`

### "Dataset not found"
- Check your `data/rdd2022_pothole/data.yaml` path
- Verify the dataset directories are correctly structured

### "Module not found"
```bash
pip install -e . --force-reinstall
```

## Next Steps

1. Fine-tune hyperparameters
2. Add your own road footage for better local accuracy
3. Create a GitHub Release with your model weights
4. Update README with your results