import cv2
import numpy as np
from tensorflow.keras.models import load_model

emotion_dict = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

model = load_model("saved_models/emotion_model.h5")

def predict_emotion(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48,48))
    img = img.reshape(1,48,48,1) / 255.0

    predictions = model.predict(img)
    index = np.argmax(predictions)

    print("Predicted Emotion:", emotion_dict[index])

predict_emotion("sample.jpg")
