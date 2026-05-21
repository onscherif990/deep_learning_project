"""Streamlit app for online digit recognition inference."""

from __future__ import annotations

import io
from pathlib import Path

# Import torch before cv2/streamlit/torchvision on Windows (avoids DLL / attr errors).
import torch

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

# Project root on path
ROOT = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(ROOT))

from src.inference import (
    draw_predictions,
    load_model,
    predict_multi_digit,
    predict_single,
    prepare_mnist_input,
)
from src.models import CustomCNN

DEFAULT_CHECKPOINT = ROOT / "models" / "best_cnn.pt"
FALLBACK_CHECKPOINT = ROOT / "models" / "cnn_regularized.pt"


@st.cache_resource
def get_model(device: str) -> torch.nn.Module:
    """Load the trained CNN checkpoint once per session."""
    model = CustomCNN(in_channels=1, num_classes=10, dropout=0.5)
    ckpt_path = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.exists() else FALLBACK_CHECKPOINT
    if not ckpt_path.exists():
        st.error(
            "No trained weights in `models/best_cnn.pt`. Predictions are unreliable until you train:\n\n"
            "```bash\npython scripts/train_cnn.py\n```\n\n"
            "Or run `notebooks/final_digit_recognition.ipynb`."
        )
        return model.to(device)
    return load_model(ckpt_path, model, device)


def confidence_chart(probs: np.ndarray) -> alt.Chart:
    """Build an Altair bar chart of per-class confidences."""
    df = pd.DataFrame({"digit": [str(i) for i in range(10)], "confidence": probs.tolist()})
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("digit:N", title="Digit"),
            y=alt.Y("confidence:Q", title="Confidence", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(
                "datum.confidence == max(datum.confidence)",
                alt.value("#2ecc71"),
                alt.value("#3498db"),
            ),
        )
        .properties(height=300, title="Prediction Confidence")
    )


def canvas_to_image(canvas_result) -> Image.Image | None:
    """Convert Streamlit canvas JSON to a PIL image."""
    if canvas_result is None or canvas_result.image_data is None:
        return None
    arr = canvas_result.image_data.astype(np.uint8)
    # Canvas returns RGBA; convert drawn strokes to grayscale digit on white bg.
    gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    return Image.fromarray(gray)


def main() -> None:
    st.set_page_config(page_title="Digit Recognition", page_icon="🔢", layout="wide")

    st.title("🔢 Handwritten & Printed Digit Recognition")
    st.markdown(
        "Upload an image or **draw a digit** on the canvas. "
        "The model detects digit regions and returns predictions with confidence scores."
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(device)

    tab_upload, tab_draw = st.tabs(["📤 Upload Image", "✏️ Draw Digit"])

    with tab_upload:
        uploaded = st.file_uploader("Upload an image (PNG, JPG)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", use_container_width=True)

            if st.button("Run Detection & Classification", key="upload_infer"):
                with st.spinner("Running inference..."):
                    preds = predict_multi_digit(image, model, device)

                if len(preds) == 1:
                    digit_str = str(preds[0].digit)
                    st.success(f"Predicted digit: **{digit_str}** (confidence: {preds[0].confidence:.2%})")
                    col_in, col_chart = st.columns([1, 2])
                    with col_in:
                        st.image(
                            prepare_mnist_input(image),
                            caption="Model input (MNIST-style 28×28)",
                            width=140,
                        )
                    with col_chart:
                        _, probs = predict_single(image, model, device)
                        st.altair_chart(confidence_chart(probs), use_container_width=True)
                else:
                    sequence = "".join(str(p.digit) for p in preds)
                    st.success(f"Detected sequence: **{sequence}**")
                    for i, p in enumerate(preds):
                        st.write(f"Digit {i+1}: **{p.digit}** — {p.confidence:.2%}")

                    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                    annotated = draw_predictions(img_bgr, preds)
                    st.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption="Detected digit regions",
                        use_container_width=True,
                    )

    with tab_draw:
        st.markdown("Draw a single digit (0–9) in the box below.")
        try:
            from streamlit_drawable_canvas import st_canvas

            canvas_result = st_canvas(
                fill_color="rgba(0, 0, 0, 0)",
                stroke_width=20,
                stroke_color="#000000",
                background_color="#FFFFFF",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )
        except ImportError:
            st.error("Install `streamlit-drawable-canvas` to enable drawing.")
            canvas_result = None

        if st.button("Predict Drawn Digit", key="draw_infer"):
            drawn = canvas_to_image(canvas_result)
            if drawn is None:
                st.warning("Please draw a digit first.")
            else:
                digit, probs = predict_single(drawn, model, device)
                col_draw, col_in = st.columns(2)
                with col_draw:
                    st.image(drawn, caption="Your drawing", width=200)
                with col_in:
                    st.image(
                        prepare_mnist_input(drawn),
                        caption="Model input (MNIST-style 28×28)",
                        width=140,
                    )
                st.success(f"Predicted digit: **{digit}** (confidence: {probs[digit]:.2%})")
                st.altair_chart(confidence_chart(probs), use_container_width=True)

    with st.sidebar:
        st.header("About")
        st.markdown(
            "**Model:** Custom CNN (Conv2D + BatchNorm + Dropout)\n\n"
            "**Dataset:** MNIST (+ SVHN for robustness)\n\n"
            "**Classes:** 0–9"
        )
        st.markdown("---")
        st.markdown("**Run locally:**\n```bash\nstreamlit run app.py\n```")


if __name__ == "__main__":
    main()
