"""Face detection and landmark-based alignment module using MTCNN."""
from typing import Optional, Tuple, List, Union
import cv2
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, fixed_image_standardization

from src.config import DEVICE, IMAGE_SIZE, DETECTION_MARGIN, DETECTION_CONF_THRESHOLD


class FaceDetector:
    """Wrapper around MTCNN for robust face detection, landmark eye-alignment, and cropping."""

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        margin: int = DETECTION_MARGIN,
        min_face_size: int = 40,
        device: str = DEVICE,
        conf_threshold: float = DETECTION_CONF_THRESHOLD,
    ):
        self.device = device
        self.image_size = image_size
        self.margin = margin
        self.conf_threshold = conf_threshold
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=True,
            select_largest=True,
        )

    def load_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> Image.Image:
        """Standardize image input into RGB PIL Image."""
        if isinstance(image_input, str):
            image = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 3 and image_input.shape[2] == 3:
                image = Image.fromarray(image_input[:, :, ::-1])
            else:
                image = Image.fromarray(image_input)
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        return image.convert("RGB")

    def _align_and_crop(
        self,
        img_np: np.ndarray,
        box: np.ndarray,
        landmarks: Optional[np.ndarray],
        margin_ratio: float = 0.28,
    ) -> Tuple[torch.Tensor, Image.Image, float]:
        """
        Rotates face using 5-point eye landmarks so eyes are horizontally aligned,
        then extracts proportional crop and standardizes to (3, 160, 160).
        """
        h, w = img_np.shape[:2]
        angle = 0.0

        if landmarks is not None and len(landmarks) >= 2:
            left_eye = landmarks[0]
            right_eye = landmarks[1]

            # Calculate rotation angle to align eye line horizontally
            dY = float(right_eye[1] - left_eye[1])
            dX = float(right_eye[0] - left_eye[0])
            angle = float(np.degrees(np.arctan2(dY, dX)))

            eye_center = (
                float((left_eye[0] + right_eye[0]) / 2.0),
                float((left_eye[1] + right_eye[1]) / 2.0),
            )

            # Apply rotation affine transform around eye center
            M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
            aligned_img = cv2.warpAffine(
                img_np,
                M,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

            # Transform box center to rotated coordinates
            box_w = float(box[2] - box[0])
            box_h = float(box[3] - box[1])
            center_x = float(box[0] + box[2]) / 2.0
            center_y = float(box[1] + box[3]) / 2.0

            pt = np.array([center_x, center_y, 1.0])
            new_center = M.dot(pt)

            side = max(box_w, box_h) * (1.0 + margin_ratio)
            x1 = int(max(0, new_center[0] - side / 2.0))
            y1 = int(max(0, new_center[1] - side / 2.0))
            x2 = int(min(w, new_center[0] + side / 2.0))
            y2 = int(min(h, new_center[1] + side / 2.0))

            crop = aligned_img[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                crop = img_np[
                    int(max(0, box[1])):int(min(h, box[3])),
                    int(max(0, box[0])):int(min(w, box[2])),
                ]
                angle = 0.0
        else:
            # Fallback to proportional bounding box crop
            margin_x = int((box[2] - box[0]) * margin_ratio / 2.0)
            margin_y = int((box[3] - box[1]) * margin_ratio / 2.0)
            x1 = max(0, int(box[0]) - margin_x)
            y1 = max(0, int(box[1]) - margin_y)
            x2 = min(w, int(box[2]) + margin_x)
            y2 = min(h, int(box[3]) + margin_y)
            crop = img_np[y1:y2, x1:x2]

        crop_resized = cv2.resize(
            crop, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )
        crop_pil = Image.fromarray(crop_resized)

        # PyTorch Tensor: (3, 160, 160) normalized via fixed_image_standardization
        tensor = torch.tensor(crop_resized, dtype=torch.float32).permute(2, 0, 1)
        tensor = fixed_image_standardization(tensor)

        return tensor, crop_pil, angle

    def detect_and_crop(
        self, image_input: Union[str, np.ndarray, Image.Image]
    ) -> Tuple[Optional[torch.Tensor], Optional[dict]]:
        """
        Detects the primary subject face, performs eye-alignment rotation,
        crops, and standardizes to (3, IMAGE_SIZE, IMAGE_SIZE) tensor.

        Returns:
            face_tensor: Torch tensor of shape (3, 160, 160) normalized, or None if no face found.
            detection_info: Dict with bounding box, probability, tilt angle, and aligned face preview.
        """
        img = self.load_image(image_input)
        img_np = np.array(img)

        # Detect bounding boxes and probabilities
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None, None

        # Filter valid face detections above threshold
        valid_indices = [
            i
            for i in range(len(boxes))
            if probs[i] is not None and probs[i] >= self.conf_threshold
        ]

        if not valid_indices:
            # Fallback: if no face meets high threshold, take highest prob if >= 0.70
            best_idx = int(np.argmax(probs))
            if probs[best_idx] is not None and probs[best_idx] >= 0.70:
                valid_indices = [best_idx]
            else:
                return None, None

        # Select primary face by largest bounding box area (subject face in foreground)
        def face_area(idx: int) -> float:
            b = boxes[idx]
            return float((b[2] - b[0]) * (b[3] - b[1]))

        primary_idx = max(valid_indices, key=face_area)
        primary_box = boxes[primary_idx].astype(int)
        conf = float(probs[primary_idx])
        primary_landmarks = landmarks[primary_idx] if landmarks is not None else None

        # Perform landmark-guided face alignment and cropping
        face_tensor, aligned_preview, tilt_angle = self._align_and_crop(
            img_np, primary_box, primary_landmarks
        )

        w, h = img.size
        info = {
            "bbox": primary_box.tolist(),
            "confidence": conf,
            "landmarks": primary_landmarks.tolist() if primary_landmarks is not None else None,
            "cropped_pil": aligned_preview,
            "tilt_angle": round(tilt_angle, 1),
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
            if prob < self.conf_threshold:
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
