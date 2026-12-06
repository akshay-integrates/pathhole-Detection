"""VGG16-based verification for reducing false positives."""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np


class PotholeVerifier:
    """VGG16-based verifier for pothole detections."""

    def __init__(self, weights_path: Optional[str] = None):
        """Initialize the verifier.

        Args:
            weights_path: Path to pretrained VGG16 weights (optional)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.vgg16(pretrained=False)

        # Modify for binary classification (pothole vs not-pothole)
        num_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(num_features, 2)

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        if weights_path:
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))

    def verify(self, crop: np.ndarray) -> float:
        """Verify if a crop contains a pothole.

        Args:
            crop: Image crop (numpy array)

        Returns:
            Probability that this is a pothole (0-1)
        """
        if crop is None or crop.size == 0:
            return 0.0

        try:
            tensor = self.transform(crop).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(tensor)
                probs = torch.softmax(output[0], dim=0)
                return probs[1].item()  # Probability of pothole class
        except Exception:
            return 0.0

    def train(self, data_dir: str, epochs: int = 10, device: str = "cpu") -> str:
        """Train the verifier on extracted crops.

        Args:
            data_dir: Directory with 'pothole' and 'not_pothole' subdirectories
            epochs: Number of training epochs
            device: Device to use

        Returns:
            Path to saved model
        """
        # Simple dataset loader
        class CropDataset(Dataset):
            def __init__(self, data_dir, transform):
                self.samples = []
                self.transform = transform
                for label, subdir in enumerate(['pothole', 'not_pothole']):
                    subdir_path = Path(data_dir) / subdir
                    for img_path in subdir_path.glob('*.jpg'):
                        self.samples.append((str(img_path), label))

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                path, label = self.samples[idx]
                img = cv2.imread(path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if self.transform:
                    img = self.transform(img)
                return img, label

        train_dataset = CropDataset(data_dir, self.transform)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.to(device)
        self.model.train()

        for epoch in range(epochs):
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}')

        # Save model
        save_path = "models/verifier.pt"
        torch.save(self.model.state_dict(), save_path)
        return save_path


class Verifier:
    """Wrapper class for verifier functionality."""

    def __init__(self):
        """Initialize verifier."""
        self.verifier = PotholeVerifier()

    def verify_crop(self, crop: np.ndarray) -> float:
        """Verify a detection crop.

        Args:
            crop: Image crop around detection

        Returns:
            Confidence score (0-1)
        """
        return self.verifier.verify(crop)

    def train(self, data_dir: str, epochs: int = 5, device: str = "cpu") -> str:
        """Train the verifier.

        Args:
            data_dir: Training data directory
            epochs: Training epochs
            device: Device to use

        Returns:
            Path to saved model
        """
        return self.verifier.train(data_dir, epochs=epochs, device=device)

    def verify_detections(self, detections: List[Dict], image: np.ndarray) -> List[Dict]:
        """Verify all detections and filter low-confidence ones.

        Args:
            detections: List of detection dictionaries with 'crop' and 'confidence'
            image: Original image

        Returns:
            Filtered detections with verification scores
        """
        verified = []
        for det in detections:
            crop = det.get('crop')
            if crop is not None:
                verify_score = self.verify_crop(crop)
                combined_conf = det.get('confidence', 0) * verify_score
                det['verified'] = True
                det['verification_score'] = verify_score
                det['combined_confidence'] = combined_conf
            else:
                det['verified'] = False
                det['verification_score'] = 0
                det['combined_confidence'] = det.get('confidence', 0)
            verified.append(det)
        return verified