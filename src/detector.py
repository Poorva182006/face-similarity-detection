"""Face detection module using MTCNN."""
from typing import Optional, Tuple, List, Union
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN

from src.config import DEVICE, IMAGE_SIZE, DETECTION_MARGIN, DETECTION_CONF_THRESHOLD


class FaceDetector:
    """Wrapper around MTCNN for robust face detection, cropping, and landmark extraction."""

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        margin: int = DETECTION_MARGIN,
        min_face_size: int = 40,
        device: str = DEVICE,
        keep_all: bool = False,
    ):
        self.device = device
        self.image_size = image_size
        self.margin = margin
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=keep_all,
            select_largest=True,
        )

    def load_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> Image.Image:
        """Standardize image input into RGB PIL Image."""
        if isinstance(image_input, str):
            image = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            # Assume OpenCV BGR if 3 channels
            if len(image_input.shape) == 3 and image_input.shape[2] == 3:
                image = Image.fromarray(image_input[:, :, ::-1])
            else:
                image = Image.fromarray(image_input)
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        return image.convert("RGB")

    def detect_and_crop(
        self, image_input: Union[str, np.ndarray, Image.Image]
    ) -> Tuple[Optional[torch.Tensor], Optional[dict]]:
        """
        Detects primary face, crops, and standardizes to (3, IMAGE_SIZE, IMAGE_SIZE) tensor.

        Returns:
            face_tensor: Torch tensor of shape (3, 160, 160) normalized, or None if no face found.
            detection_info: Dict with bounding box, probability, and cropped PIL face preview.
        """
        img = self.load_image(image_input)

        # Detect bounding boxes and probabilities
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)

        if boxes is None or len(boxes) == 0 or probs[0] is None or probs[0] < DETECTION_CONF_THRESHOLD:
            return None, None

        primary_box = boxes[0].astype(int)
        conf = float(probs[0])
        primary_landmarks = landmarks[0] if landmarks is not None else None

        # Extract normalized face tensor via MTCNN
        face_tensor = self.mtcnn(img)

        # Create cropped PIL preview with margin
        w, h = img.size
        x1 = max(0, primary_box[0] - self.margin)
        y1 = max(0, primary_box[1] - self.margin)
        x2 = min(w, primary_box[2] + self.margin)
        y2 = min(h, primary_box[3] + self.margin)
        cropped_preview = img.crop((x1, y1, x2, y2)).resize((self.image_size, self.image_size))

        info = {
            "bbox": primary_box.tolist(),
            "confidence": conf,
            "landmarks": primary_landmarks.tolist() if primary_landmarks is not None else None,
            "cropped_pil": cropped_preview,
            "original_size": (w, h),
        }

        return face_tensor, info

    def detect_all_faces(
        self, image_input: Union[str, np.ndarray, Image.Image]
    ) -> List[dict]:
        """Detect all faces in an image for visual inspection."""
        img = self.load_image(image_input)
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)

        results = []
        if boxes is None:
            return results

        w, h = img.size
        for i, box in enumerate(boxes):
            prob = float(probs[i]) if probs is not None and probs[i] is not None else 0.0
            if prob < DETECTION_CONF_THRESHOLD:
                continue
            box_int = box.astype(int)
            x1 = max(0, box_int[0] - self.margin)
            y1 = max(0, box_int[1] - self.margin)
            x2 = min(w, box_int[2] + self.margin)
            y2 = min(h, box_int[3] + self.margin)
            results.append({
                "bbox": box_int.tolist(),
                "confidence": prob,
                "landmarks": landmarks[i].tolist() if landmarks is not None else None,
                "cropped_pil": img.crop((x1, y1, x2, y2)),
            })
        return results
