import torch
# --- PyTorch unpickling patch for hsemotion ---
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load
# ----------------------------------------------

import cv2
import numpy as np
import os
import urllib.request
from hsemotion.facial_emotions import HSEmotionRecognizer

def face_scores(video_path: str) -> list[float]:
    """
    Processes a video file using OpenCV and HSEmotion,
    returning a list of float scores (surprise/fear probability) sampled once per second.
    """
    model_name = 'enet_b0_8_best_afew'
    emotion_model = HSEmotionRecognizer(model_name=model_name, device='cpu')
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return []
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  
        
    # Automatically download the Haar Cascade XML file locally if it doesn't exist
    cascade_filename = 'haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_filename):
        print("Downloading face detection weights...")
        url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
        try:
            urllib.request.urlretrieve(url, cascade_filename)
        except Exception as e:
            print(f"Warning: Could not download cascade file: {e}")
            
    face_cascade = cv2.CascadeClassifier(cascade_filename)
    
    scores = []
    frame_count = 0
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        current_sec = int(frame_count // fps)
        target_frame_index = int(current_sec * fps)
        
        if frame_count == target_frame_index:
            h, w, _ = frame.shape
            score_val = 0.0
            face_crop = None
            
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                haar_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                if len(haar_faces) > 0:
                    x, y, bw, bh = haar_faces[0]
                    face_crop = frame[y:y+bh, x:x+bw]
            except Exception:
                face_crop = None
            
            if face_crop is not None and face_crop.size > 0:
                try:
                    face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                    _, emotion_scores = emotion_model.predict_emotions(face_crop_rgb, logits=False)
                    fear_prob = float(emotion_scores[3])    # Index 3 is Fear
                    surprise_prob = float(emotion_scores[7]) # Index 7 is Surprise
                    score_val = max(fear_prob, surprise_prob)
                except Exception as e:
                    score_val = 0.0
            
            scores.append(score_val)
            
        frame_count += 1
        
    cap.release()
    return scores

if __name__ == "__main__":
    # Replace with the exact path to your real video file
    test_video = r"C:\Users\himan\OneDrive\ドキュメント\java learning\face_env\face_model.py.mp4" 
    
    print("Running face_scores...")
    results = face_scores(test_video)
    print("Scores per second:", results)