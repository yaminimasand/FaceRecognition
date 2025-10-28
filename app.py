import streamlit as st
import cv2
import tempfile
from deepface import DeepFace
import numpy as np

st.title("😊 Real-Time Emotion Detection App")
st.markdown("Upload an image or use your webcam to detect emotions!")

option = st.radio("Choose input source:", ["Upload Image", "Use Webcam"])

if option == "Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded:
        # Save to a temp file
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded.read())

        img = cv2.imread(tfile.name)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        with st.spinner("Analyzing..."):
            result = DeepFace.analyze(img_path=tfile.name, actions=['emotion'], enforce_detection=False)
            emotion = result[0]['dominant_emotion']
            st.success(f"Dominant Emotion: **{emotion}**")

elif option == "Use Webcam":
    st.info("Click 'Start' to open webcam feed")
    run = st.checkbox("Start")
    FRAME_WINDOW = st.image([])
    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.warning("No frame detected.")
            break
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']
        cv2.putText(frame, emotion, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        camera.release()
