"""Feature extraction module using pre-trained InceptionResnetV1 (FaceNet)."""
from typing import Optional, Union, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from facenet_pytorch import InceptionResnetV1

from src.config import DEVICE, PRETRAINED_WEIGHTS
from src.detector import FaceDetector


class FaceFeatureExtractor:
    """Extracts 512-dimensional facial embeddings using FaceNet."""

    def __init__(self, pretrained: str = PRETRAINED_WEIGHTS, device: str = DEVICE):
        self.device = device
        self.model = InceptionResnetV1(pretrained=pretrained).eval().to(self.device)
        self.detector = FaceDetector(device=self.device)

    def extract_embedding_from_tensor(
        self, face_tensor: torch.Tensor, use_tta: bool = True
    ) -> np.ndarray:
        """
        Extract normalized embedding from a preprocessed face tensor of shape (3, 160, 160)
        or batched (B, 3, 160, 160). Uses Test-Time Augmentation (TTA) with horizontal flip
        averaging to improve pose and lighting invariance.
        """
        if face_tensor.dim() == 3:
            face_tensor = face_tensor.unsqueeze(0)

        face_tensor = face_tensor.to(self.device)

        with torch.no_grad():
            raw_embedding = self.model(face_tensor)
            if use_tta:
                # Horizontally flip face (width dimension index 3)
                flipped_tensor = torch.flip(face_tensor, dims=[3])
                flipped_embedding = self.model(flipped_tensor)
                # Combine original + flipped embeddings
                combined = raw_embedding + flipped_embedding
                normalized_embedding = F.normalize(combined, p=2, dim=1)
            else:
                normalized_embedding = F.normalize(raw_embedding, p=2, dim=1)

        return normalized_embedding.cpu().numpy().squeeze()

    def extract_embedding(
        self, image_input: Union[str, np.ndarray, Image.Image]
    ) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """
        End-to-end extraction: detects face, crops/normalizes, and computes 512-D embedding.

        Returns:
            embedding: 512-D numpy array or None if face not detected.
            detection_info: Dict with detection metadata and cropped preview.
        """
        face_tensor, detection_info = self.detector.detect_and_crop(image_input)
        if face_tensor is None:
            return None, None

        embedding = self.extract_embedding_from_tensor(face_tensor)
        return embedding, detection_info
