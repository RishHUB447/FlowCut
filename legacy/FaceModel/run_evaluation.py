import os
from face_model import face_scores

# List the full file paths to your 5 downloaded videos here:
videos = {
    "Video 1 (Reaction)": r"C:\Users\himan\Downloads\6144018-uhd_4096_2160_25fps.mp4",
    "Video 2 (Positive)": r"C:\Users\himan\Downloads\7957709-uhd_2160_3840_30fps.mp4",
    "Video 3 (Neutral)": r"C:\Users\himan\Downloads\7262665-uhd_2160_3840_25fps.mp4",
    "Video 4 (Faceless)": r"C:\Users\himan\Downloads\14900775_1080_1920_30fps.mp4",
    "Video 5 (Dynamic)": r"c:\Users\himan\Downloads\14900775_1080_1920_30fps.mp4"
}

print("=== STARTING AUTOMATED EVALUATION ==-\n")
results_summary = {}

for name, path in videos.items():
    print(f"Processing {name}...")
    if os.path.exists(path):
        scores = face_scores(path)
        results_summary[name] = scores
        print(f"-> Scores: {scores}\n")
    else:
        print(f"-> Error: File path not found: {path}\n")

print("=== EVALUATION COMPLETE ===")