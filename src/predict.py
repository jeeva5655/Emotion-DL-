import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model
from pathlib import Path

# import local helpers in a way that works both when this module is
# imported as a package (`from src.predict import ...`) and when run
# as a script (`python src/predict.py`). Prefer relative import, fall
# back to top-level import when relative import is not available.
try:
    from .utils import preprocess_face, emotion_labels
except Exception:
    from utils import preprocess_face, emotion_labels

# resolve model path relative to project root (two levels up from this file)
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "emotion_model.h5"
model = load_model(str(MODEL_PATH))

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def predict_emotion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face,(48,48))

        face = preprocess_face(face)

        pred = model.predict(face, verbose=0)
        label = emotion_labels[np.argmax(pred)]
        # display label in Title case but keep original for logic
        label_text = label.title()

        # choose color per emotion (green for happy, red otherwise)
        color = (0,255,0) if label == "happy" else (0,0,255)

        cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
        cv2.putText(frame,label_text,(x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2)

    return frame