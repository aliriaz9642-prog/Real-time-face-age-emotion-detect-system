import cv2
import threading
from PIL import Image
from transformers import pipeline
import torch

# 1. Models Load (Ye models zyada emotions aur exact age ke liye hain)
# 'michele-v/vit-age-classifier' exact saal batane mein behtar hai
age_pipe = pipeline("image-classification", model="nateraw/vit-age-classifier")
# 'dima806/facial_emotions_image_detection' mein 7+ emotions hain
emotion_pipe = pipeline("image-classification", model="dima806/facial_emotions_image_detection")

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Global variables for results
latest_result = "Scanning..."
is_processing = False

def predict_ai(face_img):
    global latest_result, is_processing
    try:
        # PIL Image mein convert karein
        pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        
        # Age aur Emotion aik saath background mein
        age_res = age_pipe(pil_img)[0]['label']
        emo_res = emotion_pipe(pil_img)[0]['label']
        
        # Mapping for better names
        emo_map = {
            "happy": "Excited/Happy 😊",
            "sad": "Sad/Crying 😢",
            "angry": "Angry 😡",
            "surprise": "Shocked/Surprised 😲",
            "fear": "Scared 😨",
            "neutral": "Calm 😐"
        }
        latest_result = f"Age: {age_res} | Mood: {emo_map.get(emo_res, emo_res)}"
    except:
        pass
    is_processing = False

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # AI Processing (Threaded taake video lag na kare)
        if not is_processing:
            is_processing = True
            face_crop = frame[y:y+h, x:x+w]
            threading.Thread(target=predict_ai, args=(face_crop,)).start()

        # UI Display
        cv2.putText(frame, latest_result, (x, y-15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Expert Face AI (Ultra Fast)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()