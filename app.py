import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Mobile Camera Image Detection", layout="centered")

st.title("📷 Mobile Camera Image Detection")
st.write("Capture an image using your mobile camera and detect the object using deep learning.")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model = load_model()

# ---------------- CAMERA INPUT ----------------
img_file = st.camera_input("Take a picture")

if img_file is not None:
    image = Image.open(img_file).convert("RGB")
    st.image(image, caption="Captured Image", use_column_width=True)

    # ---------------- PREPROCESS ----------------
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # ---------------- PREDICTION ----------------
    preds = model.predict(img_array)
    result = decode_predictions(preds, top=3)[0]

    st.subheader("Detection Results:")
    for label, name, confidence in result:
        st.write(f"✅ **{name}** — {confidence*100:.2f}%")
