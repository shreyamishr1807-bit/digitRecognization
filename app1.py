import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import cv2
model = tf.keras.models.load_model("digit_model.h5")

st.title("MNIST Digit Predictor")
st.write("Upload an image of a digit (0-9)")

uploaded_file = st.file_uploader("Choose an image...", type=["png","jpg","jpeg"])

if uploaded_file is not None:
# Read image
    img = Image.open(uploaded_file).convert("L") # grayscale

    # Display image
    st.image(img, caption="Uploaded Image", width=150)

    # Preprocess image
    img = ImageOps.invert(img)  # invert (white digit on black)
    img = img.resize((28,28))

    img_array = np.array(img)/255.0

    # Reshape for model
    img_array = img_array.reshape(1,28,28,1)

    # Prediction
    prediction = model.predict(img_array)
    predicted_digit = np.argmax(prediction)

    st.subheader(f"Predicted Digit: {predicted_digit}")

    st.write("Confidence Scores:")
    st.bar_chart(prediction[0])