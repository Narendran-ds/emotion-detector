# main.py

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# --- Load Models ---
# Load the pre-trained face detector from OpenCV
face_cascade = cv2.CascadeClassifier('models/haarcascade_frontalface_default.xml')

# Load your pre-trained emotion classification model
# Make sure you have this file in the 'models' directory
emotion_classifier = load_model('models/emotion_model.h5')

# --- Constants ---
# Define the emotions that the model can predict
# UPDATED LIST: Added "Contempt" to match the model's 8 outputs
EMOTIONS = ["Angry", "Disgusting", "Fearful", "Happy", "Sad", "Surprising", "Neutral", "Contempt"]


# --- Main Application Logic ---
# Start capturing video from the webcam (device 0)
camera = cv2.VideoCapture(0)

print("Starting webcam feed. Press 'q' to quit.")

# Loop indefinitely to read frames from the webcam
while True:
    # Read a single frame from the video capture
    ret, frame = camera.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Convert the frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    # scaleFactor and minNeighbors can be tuned for better detection
    faces = face_cascade.detectMultiScale(gray,
                                          scaleFactor=1.1,
                                          minNeighbors=5,
                                          minSize=(30, 30),
                                          flags=cv2.CASCADE_SCALE_IMAGE)

    # --- Process Each Detected Face ---
    if len(faces) > 0:
        # Sort faces by size (largest first) to focus on the most prominent face
        faces = sorted(faces, reverse=True, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))[0]
        (fX, fY, fW, fH) = faces

        # Extract the Region of Interest (ROI) which is the face
        # The emotion model expects a 48x48 pixel grayscale image
        roi = gray[fY:fY + fH, fX:fX + fW]
        roi = cv2.resize(roi, (48, 48))
        roi = roi.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # --- Make a Prediction ---
        # Predict the emotion using the loaded Keras model
        preds = emotion_classifier.predict(roi)[0]
        
        # DEBUGGING: Print the prediction array to see its length
        print(f"Model prediction array: {preds}")
        
        predicted_index = preds.argmax()
        label = "Unknown" # Default label

        # ADDED CHECK: Ensure the predicted index is valid before accessing the list
        if predicted_index < len(EMOTIONS):
            label = EMOTIONS[predicted_index]
        else:
            print(f"Warning: Predicted index {predicted_index} is out of range for EMOTIONS list.")

        # --- Display the Results on the Frame ---
        # Set the text and bounding box color to green
        color = (0, 255, 0)
        
        # Display the predicted emotion label above the face
        cv2.putText(frame, label, (fX, fY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw a rectangle around the detected face
        cv2.rectangle(frame, (fX, fY), (fX + fW, fY + fH), color, 2)

    # Display the final frame with detections and labels in a window
    cv2.imshow('Emotion Detector', frame)

    # --- Quit Condition ---
    # Wait for the 'q' key to be pressed to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
# Release the camera and destroy all OpenCV windows
camera.release()
cv2.destroyAllWindows()
print("Webcam feed stopped.")
