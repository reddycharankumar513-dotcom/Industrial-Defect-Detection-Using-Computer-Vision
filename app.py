import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import tensorflow as tf

st.set_page_config(page_title="Industrial Defect Detection", layout="wide")
st.title("Industrial Surface Defect Detection")
st.caption("Transfer-learning prototype. It is not validated for aircraft inspection or safety-critical use.")

MODEL_PATH = Path("artifacts/defect_classifier.keras")
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)
    return None

model = load_model()
if model is None:
    st.warning("No trained model found. Train one with train.py first. The upload widget will work after the model is created.")
    st.code("python train.py --data_dir data/images --output artifacts/defect_classifier.keras")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input image", width=400)
    if model is not None:
        resized = image.resize(IMG_SIZE)
        arr = np.asarray(resized, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)
        probs = model.predict(batch, verbose=0)[0]
        class_names = ["defect", "good"]  # Must match train.py directory class order.
        idx = int(np.argmax(probs))
        st.subheader(f"Prediction: {class_names[idx]}")
        st.write({class_names[i]: float(probs[i]) for i in range(min(len(class_names), len(probs)))})
        st.warning("Predictions depend on training data and thresholding. Review false negatives carefully before any real use.")
