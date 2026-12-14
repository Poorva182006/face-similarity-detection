"""Configuration settings for Face Similarity Detection and Classification."""
from pathlib import Path
import torch

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"

# Device selection: use CUDA if available, otherwise CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Image and FaceNet model parameters
IMAGE_SIZE = 160  # FaceNet InceptionResnetV1 default input size
EMBEDDING_DIM = 512
PRETRAINED_WEIGHTS = "vggface2"  # or 'casia-webface'

# Face detection parameters
DETECTION_MARGIN = 20  # Margin to add around face bounding box
DETECTION_CONF_THRESHOLD = 0.80  # Minimum confidence for MTCNN face detection

# Classification thresholds
# For FaceNet with Cosine Similarity (range -1 to 1):
# Recommended threshold on aligned faces is around 0.62 - 0.68
DEFAULT_COSINE_THRESHOLD = 0.65

# For Euclidean / L2 Distance (range 0 to 2 for normalized embeddings):
# Typical optimal threshold is around 0.90 - 1.00
DEFAULT_EUCLIDEAN_THRESHOLD = 0.95
