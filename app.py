import streamlit as st
import numpy as np
import cv2
from PIL import Image
import av
from streamlit_webrtc import webrtc_streamer

# Existing Modules
from src.model import load_classification_model
from src.infer import predict_waste_class, load_class_names
from src.utils import get_ai_suggestions

# ===========================
# CONFIG
# ===========================
MODEL_PATH = "models/waste_cnn.h5"
CLASSES_PATH = "models/class_names.txt"
CONFIDENCE_THRESHOLD = 0.55
LIVE_CONFIDENCE_THRESHOLD = 0.65

# Setup Page
st.set_page_config(page_title="AI Waste Classifier", page_icon="♻️", layout="wide")

# ===========================
# SIDEBAR MODE SELECTION
# ===========================
st.sidebar.title("Mode Selection")
mode = st.sidebar.radio(
    "Select Mode",
    ["📹 Live Camera (Browser)", "📤 Upload Image"],
)

# ===========================
# LOAD MODEL + CLASSES
# ===========================
@st.cache_resource
def load_resources():
    model = load_classification_model(MODEL_PATH)
    class_names = load_class_names(CLASSES_PATH)
    return model, class_names


model, class_names = load_resources()

# ===========================
# MAIN HEADER
# ===========================
st.markdown(
    """
    <div style="text-align:center; padding:8px;">
        <h1 style="color:#2e7d32; margin-bottom:5px;">
            ♻️ AI Waste Classification System
        </h1>
        <p style="color:#444444;">
            Live waste detection using camera or image upload.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===========================
# HELPER (LIVE MODE ONLY)
# ===========================
def get_box_coords(width: int, height: int):
    x1, y1 = int(width * 0.15), int(height * 0.15)
    x2, y2 = int(width * 0.85), int(height * 0.85)
    return x1, y1, x2, y2


def draw_prediction_box(image_bgr, label: str, color=(0, 255, 0)):
    h, w, _ = image_bgr.shape
    x1, y1, x2, y2 = get_box_coords(w, h)

    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image_bgr,
        label,
        (x1, max(30, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    return image_bgr


# ===========================
# VIDEO PROCESSOR (LIVE)
# ===========================
class WasteVideoProcessor:
    def __init__(self):
        self.model = model
        self.class_names = class_names
        self.last_prediction = None
        self.last_confidence = 0.0
        self.recent_preds = []
        self.recent_confs = []

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        h, w, _ = img_bgr.shape
        x1, y1, x2, y2 = get_box_coords(w, h)

        crop_bgr = img_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        try:
            pred, conf = predict_waste_class(
                self.model, crop_rgb, self.class_names
            )
            conf_val = float(conf)

            if conf_val >= LIVE_CONFIDENCE_THRESHOLD:
                self.recent_preds.append(pred)
                self.recent_confs.append(conf_val)

                if len(self.recent_preds) > 8:
                    self.recent_preds.pop(0)
                    self.recent_confs.pop(0)

                candidate = max(set(self.recent_preds), key=self.recent_preds.count)
                candidate_count = self.recent_preds.count(candidate)

                if candidate_count >= 3:
                    matching_confs = [
                        c for p, c in zip(self.recent_preds, self.recent_confs) if p == candidate
                    ]
                    self.last_prediction = candidate
                    self.last_confidence = sum(matching_confs) / len(matching_confs)

                shown_label = self.last_prediction if self.last_prediction else candidate
                shown_conf = self.last_confidence if self.last_prediction else conf_val
                display_label = f"{shown_label} ({shown_conf * 100:.1f}%)"
                img_bgr = draw_prediction_box(img_bgr, display_label, color=(0, 200, 0))
            else:
                display_label = f"Hold steady in box ({conf_val * 100:.1f}%)"
                img_bgr = draw_prediction_box(img_bgr, display_label, color=(0, 165, 255))

        except Exception as e:
            cv2.putText(
                img_bgr,
                f"Err: {str(e)[:25]}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")


# =========================================================
# MODE 1: LIVE CAMERA
# =========================================================
if mode == "📹 Live Camera (Browser)":
    st.info("Hold one waste item clearly inside the box with good lighting.")

    ctx = webrtc_streamer(
        key="live-waste",
        video_processor_factory=WasteVideoProcessor,
        async_processing=True,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15},
            },
            "audio": False,
        },
    )

    pred = None
    conf = 0.0
    if ctx and ctx.state.playing and ctx.video_processor:
        pred = ctx.video_processor.last_prediction
        conf = ctx.video_processor.last_confidence

    if pred:
        suggestion = get_ai_suggestions(pred)

        st.markdown(
            f"""
            <div style="background-color:#e8f5e9; color:#111111; padding:16px; border-left:6px solid #2ecc71; border-radius:10px; margin-top:10px;">
                <h2 style="margin:0 0 6px 0; color:#1b5e20;">
                    Detected Waste: <b>{pred}</b> ({conf * 100:.1f}%)
                </h2>
                <p style="margin:0; color:#111111;"><b>Reuse:</b> {suggestion['reuse_idea']}</p>
                <p style="margin:6px 0 0 0; color:#111111;"><b>Disposal:</b> {suggestion['eco_disposal']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================================================
# MODE 2: IMAGE UPLOAD
# =========================================================
elif mode == "📤 Upload Image":

    uploaded = st.file_uploader("Upload waste image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        display_image = image.resize((640, 440))
        img_np = np.array(image)

        pred, conf = predict_waste_class(model, img_np, class_names)
        conf_val = float(conf)
        suggestion = get_ai_suggestions(pred)

        col_img, col_info = st.columns([1.5, 1])

        with col_img:
            st.image(
                display_image,
                caption="Uploaded Waste Image",
                use_container_width=False,
            )

        with col_info:
            st.markdown(
                """
                <style>
                .result-card {
                    background: linear-gradient(135deg, #e8f5e9, #f7fcf8);
                    border-radius: 18px;
                    padding: 18px;
                    border-left: 6px solid #27ae60;
                    box-shadow: 0px 4px 12px rgba(0,0,0,0.07);
                    color: #111111;
                }
                .suggest-card {
                    background: linear-gradient(135deg, #fff8d6, #fffdf2);
                    border-radius: 18px;
                    padding: 18px;
                    border-left: 6px solid #f1c40f;
                    box-shadow: 0px 4px 12px rgba(0,0,0,0.07);
                    color: #111111;
                }
                .pred {
                    font-size: 26px;
                    font-weight: 800;
                    color: #111111;
                }
                .conf-text {
                    font-size: 16px;
                    font-weight: 600;
                    color: #2e7d32;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <h3 style="margin:0; color:#2e7d32;">
                        🧠 Prediction Result
                    </h3>
                    <p style="margin:10px 0 4px 0; color:#111111;">
                        <span class="pred">{pred}</span>
                        <span class="conf-text"> ({conf_val * 100:.1f}%)</span>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if conf_val < CONFIDENCE_THRESHOLD:
                st.warning(
                    "Confidence is below 55%. The model may be unsure—try a clearer photo with good lighting and less background clutter."
                )

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="suggest-card">
                    <h3 style="margin:0; color:#8a6d00;">
                        💡 Smart Eco Suggestion
                    </h3>
                    <p style="margin:10px 0 0 0; font-size:15px; color:#111111;">
                        <b>♻ Reuse Idea:</b> {suggestion['reuse_idea']}
                    </p>
                    <p style="margin:6px 0 0 0; font-size:15px; color:#111111;">
                        <b>🗑️ Disposal Guide:</b> {suggestion['eco_disposal']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )