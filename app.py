import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_v2_mobilenetv2.keras")
IMG_SIZE = (128, 128)

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="🔢")
st.title("Handwritten Digit Recognizer (0–9)")
st.caption(
    "MobileNetV2 transfer-learning classifier trained on 264 custom paper digit crops "
    "(184 train / 40 val / 40 test). Best on cropped single-digit images."
)


@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path)


if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at: {MODEL_PATH}")
    st.stop()

model = load_model(MODEL_PATH)

uploaded = st.file_uploader(
    "Upload a cropped single-digit image",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.image(img, caption="Uploaded Crop", use_container_width=True)

    arr = np.asarray(img.resize(IMG_SIZE), dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)

    probs = model.predict(arr, verbose=0)[0]
    pred = int(np.argmax(probs))
    top3 = np.argsort(probs)[::-1][:3]

    with col2:
        st.metric("Predicted Digit", str(pred), f"{probs[pred] * 100:.2f}% confidence")
        st.write("**Top 3 predictions:**")
        for d in top3:
            st.write(f"- Digit **{int(d)}**: {probs[d] * 100:.2f}%")

    st.bar_chart({str(i): float(probs[i]) for i in range(10)})
