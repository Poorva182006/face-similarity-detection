# Face Similarity Detection and Classification Using Deep Learning

**Minor Project** | Domain: *Artificial Intelligence / Computer Vision / Deep Learning*

This project implements an end-to-end face verification and similarity classification pipeline based on deep facial embeddings. Given two facial images, the system detects, crops, and aligns faces, extracts compact 512-dimensional embeddings via pre-trained deep neural networks (**FaceNet / InceptionResnetV1**), computes similarity metrics, and classifies the pair as **"Same Person"** or **"Different Person"**.

---

## 🏗️ System Architecture

```
[Input: Two Facial Images]
             │
             ▼
[Face Detection & Alignment] ─── MTCNN (Multi-task Cascaded CNN)
             │
             ▼
[Face Preprocessing] ─────────── Crop + Normalize to 160×160 pixels
             │
             ▼
[Feature Extraction] ─────────── FaceNet (InceptionResnetV1, VGGFace2)
             │
             ▼
[Deep Embeddings] ────────────── 512-Dimensional Normalized Vector
             │
             ▼
[Similarity Comparison] ──────── Cosine Similarity & Euclidean Distance
             │
             ▼
[Decision Module] ────────────── Threshold θ (Default: 0.68)
             │
             ▼
[Output Verdict] ─────────────── "Same Person" / "Different Person" + Score
```

---

## 🚀 Quick Start

### 1. Environment & Setup
Activate your Python environment and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Application
Run the interactive user interface:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Run Benchmark Evaluation
Evaluate verification accuracy, precision, recall, F1-score, and confusion matrix:
```bash
python evaluate.py --samples 200 --threshold 0.68
```

### 4. CLI Verification
Quickly verify any pair of face images from the terminal:
```bash
python demo_verify.py path/to/image1.jpg path/to/image2.jpg
```

---

## 📊 Core Modules

- **[`src/config.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/config.py)**: Central configuration (model weights, image dimensions, default thresholds).
- **[`src/detector.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/detector.py)**: MTCNN face detection, bounding box extraction, landmark alignment, and crop preprocessing.
- **[`src/extractor.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/extractor.py)**: InceptionResnetV1 embedding model generating L2-normalized 512-D vectors.
- **[`src/similarity.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/similarity.py)**: Vector comparison (Cosine Similarity, Euclidean Distance, Match Percentage).
- **[`src/classifier.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/classifier.py)**: High-level classification decision engine and confidence score estimation.
- **[`src/evaluator.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/src/evaluator.py)**: Performance evaluation metrics (Accuracy, F1, ROC-AUC, Confusion Matrix).
- **[`app.py`](file:///c:/Users/poorv/OneDrive/Desktop/Minor%20Project/app.py)**: Interactive Streamlit UI for user uploads, visual inspection, and evaluation dashboards.

---

## 📖 Theoretical References
1. **FaceNet**: Schroff et al., *A Unified Embedding for Face Recognition and Clustering*, CVPR 2015.
2. **DeepFace**: Taigman et al., *Closing the Gap to Human-Level Performance in Face Verification*, CVPR 2014.
3. **ArcFace**: Deng et al., *Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
4. **VGGFace2**: Cao et al., *A Dataset for Recognising Faces Across Pose and Age*, FG 2018.
