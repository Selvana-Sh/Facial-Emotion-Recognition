import cv2
import numpy as np
import time
from keras.models import load_model

# Load model
model = load_model('best_model.h5')

# Webcam
video = cv2.VideoCapture(0)

# Face detector
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
faceDetect = cv2.CascadeClassifier(cascade_path)

# Labels
labels_dict = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# Colors (BGR format)
emotion_colors = {
    0: ((0, 0, 255), (255, 255, 255)),     
    1: ((255, 0, 255), (255, 255, 255)),   
    2: ((0, 165, 255), (255, 255, 255)),   
    3: ((0, 255, 255), (0, 0, 0)),         
    4: ((255, 255, 255), (0, 0, 0)),       
    5: ((255, 0, 0), (255, 255, 255)),     
    6: ((0, 255, 0), (255, 255, 255))      
}

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = faceDetect.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, "No Face Detected", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        sub_face = gray[y:y+h, x:x+w]
        resized = cv2.resize(sub_face, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))

        # Prediction
        result = model.predict(reshaped, verbose=0)
        label = np.argmax(result, axis=1)[0]

        # Get colors
        color, text_color = emotion_colors[label]

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Label background (make sure it doesn't go off screen)
        y_label_top = max(y - 40, 0)
        y_text = max(y - 10, 10)

        cv2.rectangle(frame, (x, y_label_top), (x+w, y), color, -1)

        # Put label text
        cv2.putText(frame, labels_dict[label], (x+5, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

    # Show frame
    cv2.imshow('Emotion Detection', frame)

    # Lower FPS (adjust if needed)
    if cv2.waitKey(30) & 0xFF == 27:  # ESC to exit
        break


    time.sleep(0.03)

# Cleanup
video.release()
cv2.destroyAllWindows()