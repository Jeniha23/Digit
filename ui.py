from tensorflow.keras.models import load_model
import streamlit as st
from PIL import Image
import numpy as np

model = load_model("digit_model.h5")

st.title("Handwritten Digit Recognition")
uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image)
    image = image.convert("L")
    image = image.resize((28, 28))
    image_array = np.array(image)
    image_array = 255 - image_array

    image_array = image_array / 255.0
    image_array = image_array.reshape(
    1, 28, 28)
    prediction = model.predict(
    image_array)
    predicted_digit = np.argmax(
    prediction)
    st.write(
    "Predicted Digit:",
    predicted_digit)
    confidence = np.max(prediction) * 100

    st.write("Predicted Digit:", predicted_digit)
    st.write(f"Confidence: {confidence:.2f}%")

