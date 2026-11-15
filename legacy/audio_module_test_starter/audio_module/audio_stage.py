from pathlib import Path
import json
import subprocess

import librosa
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from transformers import pipeline

TARGETS = {"Laughter", "Giggle", "Chuckle, chortle", "Belly laugh", "Screaming",
           "Shout", "Yell", "Applause", "Cheering", "Gasp", "Crowd"}
MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"


def norm(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def extract_audio(video_path, wav_path, duration=600):
    """Extract mono 16 kHz audio from the start of a video with FFmpeg."""
    video_path, wav_path = Path(video_path), Path(wav_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-ss", "0", "-t", str(duration), "-i", str(video_path),
           "-vn", "-ac", "1", "-ar", "16000", str(wav_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg not found. Install it and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"FFmpeg failed:\\n{exc.stderr}") from exc
    return wav_path


def audio_scores(wav_path, use_events=True, w=(0.5, 0.3, 0.2)):
    y, sr = librosa.load(str(wav_path), sr=16000)
    n = int(len(y) // sr)
    if n == 0:
        raise ValueError("Audio is too short or could not be read.")
    segs = [y[i * sr:(i + 1) * sr] for i in range(n)]
    rms = norm([np.sqrt(np.mean(s ** 2)) for s in segs])
    cent = norm([librosa.feature.spectral_centroid(y=s, sr=sr).mean() for s in segs])

    if not use_events:
        scores = 0.7 * rms + 0.3 * cent
    else:
        clf = pipeline("audio-classification", model=MODEL_NAME,
                       device=0 if torch.cuda.is_available() else -1)
        ev = []
        for i in range(0, n, 16):
            batch = [{"array": s, "sampling_rate": 16000} for s in segs[i:i + 16]]
            outs = clf(batch, top_k=50, batch_size=16)
            for out in outs:
                ev.append(max([x["score"] for x in out if x["label"] in TARGETS], default=0.0))
        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scores = w[0] * norm(ev) + w[1] * rms + w[2] * cent
    return norm(uniform_filter1d(scores, size=3)).tolist()


def top_moments(scores, n=8, pad=8, min_gap=15):
    s = uniform_filter1d(np.asarray(scores), size=5)
    peaks, _ = find_peaks(s, distance=min_gap)
    best = sorted(peaks, key=lambda p: s[p], reverse=True)[:n]
    return sorted([{"start": max(0, int(p-pad)), "end": int(p+pad), "score": float(s[p])}
                   for p in best], key=lambda m: m["start"])


def run_audio_stage(wav_path, out_json, force=False):
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.exists() and not force:
        with out_json.open(encoding="utf-8") as f:
            return json.load(f)
    sc = audio_scores(wav_path)
    out = {"scores": sc, "moments": top_moments(sc)}
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def save_score_plot(scores, moments, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 3))
    plt.plot(scores)
    for m in moments:
        plt.axvspan(m["start"], m["end"], alpha=0.2, color="orange")
    plt.xlabel("second")
    plt.ylabel("score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
