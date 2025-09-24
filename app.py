import cv2
import streamlit as st
import numpy as np
from datetime import datetime
import os

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('C:/Users/djebb/Downloads/haarcascade_frontalface_default.xml')

# Create folder to save images
save_folder = "detected_faces"
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# Streamlit App
st.title("Face Detection with Viola-Jones Algorithm")
st.write("""
**Instructions:**  
1. Click 'Start Detection' to open your webcam.  
2. Detected faces will be highlighted in real-time.  
3. Images with detected faces are automatically saved in 'detected_faces' folder.  
4. Adjust detection parameters and rectangle color in the sidebar.
""")

# Sidebar settings
st.sidebar.header("Detection Settings")
scale_factor = st.sidebar.slider("Scale Factor", 1.1, 2.0, 1.3, 0.1)
min_neighbors = st.sidebar.slider("Min Neighbors", 1, 10, 5, 1)
rect_color = st.sidebar.color_picker("Rectangle Color", "#00FF00")
# Convert hex to BGR for OpenCV
rect_color_bgr = tuple(int(rect_color.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))

# Webcam feed placeholder
frame_placeholder = st.empty()

# Start/Stop buttons
start_detection = st.button("Start Detection")
stop_detection = st.button("Stop Detection")

# Streamlit session state to control the loop
if "running" not in st.session_state:
    st.session_state.running = False

if start_detection:
    st.session_state.running = True

if stop_detection:
    st.session_state.running = False

# Main detection loop
cap = cv2.VideoCapture(0)

while st.session_state.running:
    ret, frame = cap.read()
    if not ret:
        st.warning("Failed to grab frame from webcam")
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), rect_color_bgr, 2)
    
    # Display in Streamlit
    frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
    
    # Save detected faces
    if len(faces) > 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        filename = os.path.join(save_folder, f"face_{timestamp}.png")
        cv2.imwrite(filename, frame)

# Release webcam when stopped
cap.release()
cv2.destroyAllWindows()

