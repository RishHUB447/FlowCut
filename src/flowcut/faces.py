"""Face reactions: who is on screen, what their face is doing.

Detection: YuNet (OpenCV DNN) - handles angles and lighting far better than
Haar cascades, and every cut of a podcast has a face somewhere.
Expression: HSEmotion EfficientNet-B0 (8 AffectNet classes) through ONNX runtime,
so this stage needs no torch and no GPU.

Sampled with ffmpeg (`fps=2`) rather than random frame seeks: exact timestamps,
fast on hour-long files.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import cache
from .config import MODELS_DIR, ffmpeg_bin

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
EMOTION_FILE = "enet_b0_8_best_afew.onnx"
EMOTION_URL = ("https://raw.githubusercontent.com/HSE-asavchenko/face-emotion-recognition/"
               "main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx")

EMOTIONS = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
REACTION_EMOTIONS = ("surprise", "fear", "happiness")


def _download(name: str, url: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / name
    if path.exists() and path.stat().st_size > 1000:
        return path
    import urllib.request

    print(f"[faces] downloading {name} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def ensure_models() -> tuple[Path, Path]:
    return _download(YUNET_FILE, YUNET_URL), _download(EMOTION_FILE, EMOTION_URL)


class FaceAnalyzer:
    def __init__(self, detector: str = "yunet", max_faces: int = 2):
        self.detector_kind = detector
        self.max_faces = max_faces
        yunet_path, emotion_path = ensure_models()
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(emotion_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        if detector == "haar":
            cascade = MODELS_DIR / "haarcascade_frontalface_default.xml"
            if not cascade.exists():
                import urllib.request
                urllib.request.urlretrieve(
                    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
                    "haarcascade_frontalface_default.xml", cascade)
            # OpenCV 5 moved the cascade API; keep it working on both.
            cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
                getattr(cv2, "objdetect", None), "CascadeClassifier", None)
            if cascade_cls is None:
                raise RuntimeError("Haar cascade detector is not available in this OpenCV build")
            self.cascade = cascade_cls(str(cascade))
            self.yunet = None
        else:
            self.yunet = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), score_threshold=0.55,
                nms_threshold=0.3, top_k=5000,
            )
            self.cascade = None

    # ---- detection -------------------------------------------------------
    def detect(self, img: np.ndarray) -> list[dict]:
        h, w = img.shape[:2]
        faces: list[dict] = []
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, raw = self.yunet.detect(img)
            if raw is not None:
                for f in raw:
                    x, y, fw, fh = f[:4]
                    faces.append({"box": (float(x), float(y), float(fw), float(fh)),
                                  "score": float(f[-1])})
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self.cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)):
                faces.append({"box": (float(x), float(y), float(fw), float(fh)), "score": 1.0})
        faces.sort(key=lambda f: f["box"][2] * f["box"][3], reverse=True)
        return faces[: self.max_faces]

    # ---- expression ------------------------------------------------------
    def classify(self, img: np.ndarray, box: tuple[float, float, float, float]) -> dict:
        x, y, w, h = box
        pad = 0.18
        x0 = max(0, int(x - w * pad))
        y0 = max(0, int(y - h * pad))
        x1 = min(img.shape[1], int(x + w * (1 + pad)))
        y1 = min(img.shape[0], int(y + h * (1 + pad)))
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            return {}
        crop = cv2.resize(crop, (224, 224))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        for i, (m, s) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
            rgb[..., i] = (rgb[..., i] - m) / s
        tensor = rgb.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        return {name: float(probs[i]) for i, name in enumerate(EMOTIONS)}


def extract_frames(video: Path, out_dir: Path, fps_sample: float, max_seconds: float | None) -> tuple[int, float]:
    """Decode a fixed sample rate to jpgs; returns (count, effective fps)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f_*.jpg"):
        old.unlink()
    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
    ]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-vf", f"fps={fps_sample},scale='min(960,iw)':-2", "-q:v", "3",
            str(out_dir / "f_%06d.jpg")]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"frame extraction failed: {proc.stderr.strip()[:400]}")
    frames = sorted(out_dir.glob("f_*.jpg"))
    return len(frames), fps_sample


def analyze_faces(video: str | Path, out_json: str | Path, settings) -> dict:
    video, out_json = Path(video), Path(out_json)
    signature = {"stage": "faces", "max_seconds": settings.max_seconds,
                 "fps": settings.face_fps, "detector": settings.face_detector,
                 "max_faces": settings.max_faces}
    if cache.fresh(out_json, **signature) and not settings.should_rerun("faces"):
        return json.loads(out_json.read_text(encoding="utf-8"))

    analyzer = FaceAnalyzer(settings.face_detector, settings.max_faces)
    frame_dir = out_json.parent / "face_frames"
    count, fps_sample = extract_frames(video, frame_dir, settings.face_fps, settings.max_seconds)
    print(f"[faces] sampling {count} frames at {fps_sample}/s ({settings.face_detector})")

    samples = []
    settings.report("reading faces", 68)
    for i, fpath in enumerate(sorted(frame_dir.glob("f_*.jpg"))):
        if i % 8 == 0:
            settings.report("reading faces", 68 + 16 * (i / max(1, count)))
        img = cv2.imread(str(fpath))
        if img is None:
            continue
        t = i / fps_sample
        faces = analyzer.detect(img)
        rec = {"t": round(t, 3), "n_faces": len(faces), "face": 1.0 if faces else 0.0,
               "area": 0.0}
        if faces:
            h, w = img.shape[:2]
            best = max(faces, key=lambda f: f["box"][2] * f["box"][3])
            rec["area"] = round((best["box"][2] * best["box"][3]) / (w * h), 4)
            for face in faces:
                probs = analyzer.classify(img, face["box"])
                for name, p in probs.items():
                    key = f"p_{name}"
                    rec[key] = round(max(rec.get(key, 0.0), p), 4)
            if len(faces) > 1:
                rec["multi"] = 1.0
        samples.append(rec)
        if i % 300 == 0:
            print(f"[faces]  frame {i}/{count}", end="\r", flush=True)
    print(" " * 40, end="\r")

    n_sec = int(max((s["t"] for s in samples), default=0)) + 1
    # bucket once: rescanning every sample per second is quadratic on an hour-long file
    by_second: dict[int, list[dict]] = {}
    for s in samples:
        by_second.setdefault(int(s["t"]), []).append(s)
    rows = []
    for t in range(n_sec):
        bucket = by_second.get(t, [])
        face_samples = [s for s in bucket if s["face"]]
        row = {"t": t, "face": round(len(face_samples) / len(bucket), 3) if bucket else 0.0}
        for name in EMOTIONS:
            key = f"p_{name}"
            vals = [s.get(key, 0.0) for s in face_samples]
            row[name] = round(max(vals), 3) if vals else 0.0
        row["area"] = round(max((s["area"] for s in bucket), default=0.0), 4)
        row["multi"] = 1.0 if any(s.get("multi") for s in bucket) else 0.0
        if face_samples:
            top = max(REACTION_EMOTIONS, key=lambda e: row[e])
            row["dominant"] = top if row[top] >= 0.4 else "neutral"
        else:
            row["dominant"] = "none"
        rows.append(row)

    reaction = np.array([max(r["surprise"], r["fear"]) for r in rows])
    data = {
        **cache.meta(**signature),
        "detector": settings.face_detector,
        "sample_fps": fps_sample,
        "n_frames": count,
        "per_second": rows,
        "reaction": [round(float(v), 3) for v in reaction],
        "moments": face_moments(rows),
        "stats": {
            "face_pct": round(100 * sum(1 for r in rows if r["face"] > 0) / max(1, len(rows)), 1),
            "mean_surprise": round(float(np.mean([r["surprise"] for r in rows])), 4),
            "mean_fear": round(float(np.mean([r["fear"] for r in rows])), 4),
            "peak_surprise": round(float(reaction.max()), 3) if len(reaction) else 0.0,
        },
    }
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"[faces] face in {data['stats']['face_pct']}% of seconds, "
          f"peak surprise {data['stats']['peak_surprise']}")
    return data


def face_moments(rows: list[dict], min_gap: int = 10, limit: int = 10) -> list[dict]:
    """Seconds where the face visibly reacts - a shock or a laugh."""
    if not rows:
        return []
    score = np.array([max(r["surprise"], r["fear"], r["happiness"] * 0.6) for r in rows])
    peaks = []
    for t in range(1, len(score) - 1):
        if score[t] >= score[t - 1] and score[t] >= score[t + 1] and score[t] > 0.45:
            if not peaks or t - peaks[-1] >= min_gap:
                peaks.append(t)
            elif score[t] > score[peaks[-1]]:
                peaks[-1] = t
    peaks.sort(key=lambda p: score[p], reverse=True)
    return [{"start": max(0, p - 1), "end": p + 1, "peak": p,
             "score": round(float(score[p]), 3)} for p in sorted(peaks[:limit])]


def save_plot(data: dict, path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = data["per_second"]
    t = [r["t"] for r in rows]
    plt.figure(figsize=(16, 3))
    plt.plot(t, [r["face"] for r in rows], label="face present", color="#09c", alpha=0.5)
    plt.plot(t, data["reaction"], label="surprise/fear", color="#c00")
    plt.plot(t, [r["happiness"] for r in rows], label="happiness", color="#0a0", alpha=0.6)
    plt.legend(fontsize=8)
    plt.xlabel("second")
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120)
    plt.close()
    return path
