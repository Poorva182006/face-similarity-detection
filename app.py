"""Streamlit Web Application: Face Similarity Detection and Classification Using Deep Learning."""
import io
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

# Add workspace root to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.config import (
    DEFAULT_COSINE_THRESHOLD,
    DEFAULT_EUCLIDEAN_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    EMBEDDING_DIM,
)
from src.classifier import FaceSimilarityClassifier
from src.evaluator import ModelEvaluator

# Page Configuration
st.set_page_config(
    page_title="Face Similarity Detection & Classification",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(
            90deg,
            #A78BFA,
            #38BDF8,
            #F472B6
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
        letter-spacing: -0.5px;
    }

    .sub-header {
        font-size: 1.15rem;
        color: #A1A1AA;
        margin-bottom: 1.8rem;
        font-weight: 400;
    }

    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .match-badge {
        display: inline-block;
        padding: 0.6rem 1.8rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1.25rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .match-same {
        background-color: #DCFCE7;
        color: #166534;
        border: 2px solid #86EFAC;
    }

    .match-diff {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 2px solid #FCA5A5;
    }

    .info-box {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 0.8rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading FaceNet (InceptionResnetV1) & MTCNN models...")
def get_classifier():
    """Cache model weights across Streamlit reruns."""
    return FaceSimilarityClassifier()


def draw_bounding_box(image: Image.Image, bbox: list, label: str = "Face") -> Image.Image:
    """Draw bounding box on original image for visualization."""
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    x1, y1, x2, y2 = bbox
    # Draw thicker outline
    for offset in range(3):
        draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline="#3B82F6")
    draw.text((x1, max(0, y1 - 15)), label, fill="#2563EB")
    return img_copy


def main():
    # Sidebar Controls
    st.sidebar.title(" System Settings")
    st.sidebar.markdown(f"**Runtime Device:** `{DEVICE.upper()}`")
    st.sidebar.markdown(f"**Model:** `FaceNet (InceptionResnetV1)`")
    st.sidebar.markdown(f"**Embedding Dim:** `{EMBEDDING_DIM}-D`")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Threshold Tuning")

    threshold = st.sidebar.slider(
        "Cosine Similarity Threshold",
        min_value=0.30,
        max_value=0.90,
        value=float(DEFAULT_COSINE_THRESHOLD),
        step=0.005,
        format="%.3f",
        help="Pairs with cosine similarity ≥ this value are classified as Same Person."
    )

    st.sidebar.markdown(
        """
        **Decision Boundary Guide:**

        - `0.405`: LFW-calibrated threshold
        - `Above 0.405`: Stricter — fewer false positives,
          potentially more false negatives.
        - `Below 0.405`: More permissive — potentially fewer
          false negatives, more false positives.

        """
    )

    st.sidebar.caption(
        "The selected threshold is specific to the LFW evaluation "
        "dataset and preprocessing setup."
    )

    # Main Header
    st.markdown("<div class='main-header'>👤 Face Similarity Detection & Classification</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Deep Learning-based Facial Verification using MTCNN & FaceNet Embeddings</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🔍 Face Comparison", "📊 Benchmark & Evaluation", "📖 Architecture & Methodology"])

    # ------------------ TAB 1: FACE COMPARISON ------------------
    with tab1:
        st.markdown("### Compare Two Facial Images")
        st.write("Upload two images containing faces or test with preloaded samples to classify identity similarity.")

        input_mode = st.radio(
            "Select Input Source:",
            [
                "Preset: Same Person (Positive Match)",
                "Preset: Different Person (Negative Match)",
                "File Upload",
                " Live Webcam Capture",
            ],
            horizontal=True,
        )

        img1 = None
        img2 = None

        if input_mode == "Preset: Same Person (Positive Match)":
            p1 = BASE_DIR / "data" / "samples" / "person1_a.jpg"
            p2 = BASE_DIR / "data" / "samples" / "person1_b.jpg"
            if p1.exists() and p2.exists():
                img1 = Image.open(p1).convert("RGB")
                img2 = Image.open(p2).convert("RGB")
                st.info("Loaded preset: Same individual under different lighting and angles.")
        elif input_mode == "Preset: Different Person (Negative Match)":
            p1 = BASE_DIR / "data" / "samples" / "person1_a.jpg"
            p2 = BASE_DIR / "data" / "samples" / "person2_a.jpg"
            if p1.exists() and p2.exists():
                img1 = Image.open(p1).convert("RGB")
                img2 = Image.open(p2).convert("RGB")
                st.info("Loaded preset: Two completely distinct individuals.")
        elif input_mode == " Live Webcam Capture":
            col_cam1, col_cam2 = st.columns(2)
            with col_cam1:
                st.markdown("####  Capture Face 1")
                cam1 = st.camera_input("Take photo for Face 1", key="cam1")
                if cam1 is not None:
                    img1 = Image.open(cam1).convert("RGB")
            with col_cam2:
                st.markdown("####  Capture Face 2")
                cam2 = st.camera_input("Take photo for Face 2", key="cam2")
                if cam2 is not None:
                    img2 = Image.open(cam2).convert("RGB")
        else:
            col_input1, col_input2 = st.columns(2)
            with col_input1:
                st.markdown("####  Person Image 1")
                file1 = st.file_uploader("Upload Image 1", type=["jpg", "jpeg", "png"], key="file1")
                if file1 is not None:
                    img1 = Image.open(file1).convert("RGB")
            with col_input2:
                st.markdown("####  Person Image 2")
                file2 = st.file_uploader("Upload Image 2", type=["jpg", "jpeg", "png"], key="file2")
                if file2 is not None:
                    img2 = Image.open(file2).convert("RGB")

        if img1 is not None and img2 is not None:
            # Show preview of loaded images
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.image(img1, caption="Input Face 1", width=220)
            with pcol2:
                st.image(img2, caption="Input Face 2", width=220)

            # Verification Button
            if st.button(" Analyze & Compare Faces", type="primary", use_container_width=True):
                with st.spinner("Detecting faces, extracting 512-D embeddings, and comparing..."):
                    classifier = get_classifier()
                    res = classifier.verify_image_pair(img1, img2, threshold=threshold)

                if not res["success"]:
                    st.error(res["error"])
                else:
                    st.markdown("---")
                    st.markdown("###  Classification Result")

                    # Primary Verdict Badge
                    is_same = res["is_match"]
                    badge_class = "match-same" if is_same else "match-diff"
                    verdict_text = "MATCH: SAME PERSON" if is_same else "NO MATCH: DIFFERENT PERSON"

                    col_verdict, col_metrics = st.columns([1, 2])

                    with col_verdict:
                        st.markdown(
                            f"<div style='text-align:center; padding: 1.5rem 0;'>"
                            f"<div class='match-badge {badge_class}'>{verdict_text}</div>"
                            f"<p style='margin-top: 1rem; color: #64748B;'>Confidence: <b>{res['confidence']}%</b></p>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    with col_metrics:
                        m1, m2, m3 = st.columns(3)
                        cos_sim = res["metrics"]["cosine_similarity"]
                        euc_dist = res["metrics"]["euclidean_distance"]
                        match_pct = res["metrics"]["match_percentage"]

                        m1.metric("Cosine Similarity", f"{cos_sim:.4f}", f"Threshold: {threshold}")
                        m2.metric("Euclidean Distance", f"{euc_dist:.4f}")
                        m3.metric("Estimated Match", f"{match_pct}%")

                        # Progress Bar for Cosine Similarity
                        # Normalize -1..1 to 0..1 for progress bar
                        prog_val = max(0.0, min(1.0, (cos_sim + 1.0) / 2.0))
                        st.progress(prog_val, text=f"Similarity Intensity: {int(prog_val * 100)}%")

                    st.markdown("---")
                    st.markdown("###  Detection & Preprocessing Details")

                    d1, d2 = st.columns(2)
                    info1 = res["detection_info"]["image1"]
                    info2 = res["detection_info"]["image2"]

                    with d1:
                        tilt1 = info1.get("tilt_angle", 0.0)
                        align_msg1 = f" | Eye Tilt Aligned: {tilt1:+.1f}°" if abs(tilt1) > 1.0 else " | Upright"
                        st.caption(f"Image 1 Detection (Conf: {info1['confidence'] * 100:.1f}%{align_msg1})")
                        boxed1 = draw_bounding_box(img1, info1["bbox"], f"Face ({info1['confidence']:.2f})")
                        st.image(boxed1, caption="Detected Face Bounding Box", use_container_width=True)
                        if "cropped_pil" in info1:
                            st.image(info1["cropped_pil"], caption="Aligned & Normalized Face (160x160)", width=140)

                    with d2:
                        tilt2 = info2.get("tilt_angle", 0.0)
                        align_msg2 = f" | Eye Tilt Aligned: {tilt2:+.1f}°" if abs(tilt2) > 1.0 else " | Upright"
                        st.caption(f"Image 2 Detection (Conf: {info2['confidence'] * 100:.1f}%{align_msg2})")
                        boxed2 = draw_bounding_box(img2, info2["bbox"], f"Face ({info2['confidence']:.2f})")
                        st.image(boxed2, caption="Detected Face Bounding Box", use_container_width=True)
                        if "cropped_pil" in info2:
                            st.image(info2["cropped_pil"], caption="Aligned & Normalized Face (160x160)", width=140)

 
   
    # ------------------ TAB 2: BENCHMARK & EVALUATION ------------------
    with tab2:
        st.markdown("### Verification Benchmark & Performance Evaluation")

        results_dir = BASE_DIR / "data" / "evaluation" / "results"
        metrics_path = results_dir / "lfw_test_metrics.json"
        roc_path = results_dir / "roc_curve.png"
        confusion_path = results_dir / "confusion_matrix.png"

        if metrics_path.exists():
            metrics = pd.read_json(metrics_path, typ="series").to_dict()

            st.success(
                "Evaluation completed using the Labeled Faces in the Wild (LFW) dataset."
            )

            st.markdown("#### Test Performance")

            metric_cols = st.columns(4)
            metric_cols[0].metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            metric_cols[1].metric("Precision", f"{metrics['precision'] * 100:.2f}%")
            metric_cols[2].metric("Recall", f"{metrics['recall'] * 100:.2f}%")
            metric_cols[3].metric("F1-score", f"{metrics['f1_score'] * 100:.2f}%")

            metric_cols = st.columns(4)
            metric_cols[0].metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
            metric_cols[1].metric("Selected Threshold", f"{metrics['threshold']:.3f}")
            metric_cols[2].metric(
                "False Acceptance Rate",
                f"{metrics['false_acceptance_rate'] * 100:.2f}%"
            )
            metric_cols[3].metric(
                "False Rejection Rate",
                f"{metrics['false_rejection_rate'] * 100:.2f}%"
            )

            st.markdown("#### Evaluation Dataset")
            dataset_cols = st.columns(3)
            dataset_cols[0].metric("Training Pairs", f"{metrics['valid_training_pairs']:,}")
            dataset_cols[1].metric("Test Pairs", f"{metrics['valid_test_pairs']:,}")
            dataset_cols[2].metric("Test Pairs Skipped", f"{metrics['test_pairs_skipped']:,}")

            st.caption(
                f"Training accuracy: {metrics['training_accuracy'] * 100:.2f}%. "
                "The threshold was selected using the LFW development-training pairs "
                "and evaluated on the separate LFW development-test pairs."
            )

            st.markdown("#### Confusion Matrix")
            confusion_matrix_values = metrics["confusion_matrix"]
            cm_cols = st.columns(4)
            cm_cols[0].metric("True Negatives", confusion_matrix_values["true_negative"])
            cm_cols[1].metric("False Positives", confusion_matrix_values["false_positive"])
            cm_cols[2].metric("False Negatives", confusion_matrix_values["false_negative"])
            cm_cols[3].metric("True Positives", confusion_matrix_values["true_positive"])

            if roc_path.exists():
                st.markdown("#### ROC Curve")
                st.image(str(roc_path), use_container_width=True)
            else:
                st.info("ROC curve image was not found in the evaluation results folder.")

            if confusion_path.exists():
                st.markdown("#### Confusion Matrix Heatmap")
                st.image(str(confusion_path), use_container_width=True)
            else:
                st.info("Confusion matrix image was not found in the evaluation results folder.")

        else:
            st.warning(
                "LFW evaluation results were not found. Run evaluate_lfw.py first "
                "to generate lfw_test_metrics.json."
            )

        st.markdown("#### Evaluation Methodology")

        st.write("""
        The system was evaluated using labelled facial image pairs from the
        **Labeled Faces in the Wild (LFW)** dataset.

        **1. Positive pairs:** Two images belonging to the same individual.

        **2. Negative pairs:** Two images belonging to different individuals.

        **3. Feature extraction:** FaceNet generated a 512-dimensional embedding
        for each detected face.

        **4. Similarity calculation:** Cosine similarity was calculated between
        the embeddings.

        **5. Threshold selection:** The similarity threshold was selected using
        the LFW development-training pairs.

        **6. Testing:** The selected threshold was evaluated on the separate
        LFW development-test pairs.

        **7. Performance evaluation:** Predictions were compared with actual
        labels using accuracy, precision, recall, F1-score, ROC-AUC,
        false acceptance rate, false rejection rate, and a confusion matrix.
        """)

        st.info(
            "The reported metrics describe this LFW evaluation setup. "
            "The selected threshold is dataset- and preprocessing-dependent; "
            "it should not be treated as a universal threshold for every application."
        )


    # ------------------ TAB 3: ARCHITECTURE & METHODOLOGY ------------------
    with tab3:
        st.markdown("### 🏛️ System Architecture & Deep Learning Pipeline")
        st.markdown(
            """
            This project follows the methodology outlined in the **Minor Project Proposal**:
            
            ```
            [Input: Two Facial Images]
                         │
                         ▼
            [Step 1: Face Detection & Landmark Extraction] ──── MTCNN (Multi-task Cascaded CNN)
                         │
                         ▼
            [Step 2: Preprocessing & Alignment] ─────────────── Crop + Resize to 160×160 + Margin
                         │
                         ▼
            [Step 3: Deep Feature Extraction] ───────────────── InceptionResnetV1 (FaceNet, VGGFace2)
                         │
                         ▼
            [Step 4: L2 Embedding Generation] ───────────────── 512-Dimensional Unit Vector
                         │
                         ▼
            [Step 5: Metric Similarity Comparison] ──────────── Cosine Similarity / Euclidean Distance
                         │
                         ▼
            [Step 6: Threshold Decision Boundary] ───────────── Threshold θ (Default: 0.68)
                         │
                         ▼
            [Output: Classification & Confidence Score] ─────── 'Same Person' / 'Different Person'
            ```
            
            #### 📚 Key Academic References:
            1. **FaceNet (CVPR 2015)**: *Unified Embedding for Face Recognition and Clustering* (Schroff et al.)
            2. **DeepFace (CVPR 2014)**: *Closing the Gap to Human-Level Performance* (Taigman et al.)
            3. **ArcFace (CVPR 2019)**: *Additive Angular Margin Loss for Deep Face Recognition* (Deng et al.)
            4. **VGGFace2 (2018)**: *A Dataset for Recognising Faces Across Pose and Age* (Cao et al.)
            """
        )


if __name__ == "__main__":
    main()
