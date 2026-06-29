from tensorflow.keras.models import load_model
import streamlit as st
from PIL import Image
import numpy as np
#load the previouslt trained model
model = load_model("digit_model.h5")
#creating a webpage 
st.title("Handwritten Digit Recognition")
#allows user to select image from computer
uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)
#uploaded image will be displayed on the page
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image)
    #converts the image to greyscale and resize it to 28*28 pixels
    image = image.convert("L")
    image = image.resize((28, 28))
    #converting image into array using numpy
    image_array = np.array(image)
    #converting the pixel values between 0 to 1 for better prediction
    image_array = image_array / 255.0
    #reshape it as 1 image ,28*28 pixel
    image_array = image_array.reshape(
    1, 28, 28)
    #model checks the image and the output will be in probabilities  due to softmax  
    prediction = model.predict(
    image_array)
    #model chooses the highest probability which is the position of the digit
    predicted_digit = np.argmax(
    prediction)

    #display the predicted digit
    st.write(
    "Predicted Digit:",
    predicted_digit)

