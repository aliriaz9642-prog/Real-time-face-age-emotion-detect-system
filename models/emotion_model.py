from transformers import pipeline
import torch

device = 0 if torch.cuda.is_available() else -1

# Google ka standard model
emotion_pipeline = pipeline(
    "image-classification", 
    model="google/vit-base-patch16-224",
    use_fast=True,
    device=device
)

def predict_emotion(face_img):
    try:
        result = emotion_pipeline(face_img)
        return result[0]['label'].split(',')[0]
    except:
        return "Analyzing..."