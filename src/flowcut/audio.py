"""Audio understanding: what is happening in the sound, second by second.

Three signal families, all free and local:
  * AudioSet event tags (AST)  -> laughter, gasp, scream, cheering, applause, speech, music
  * speech emotion (wav2vec2)  -> happy / angry / sad / neutral voice
  * librosa                    -> loudness, brightness, onset flux

Every value is stored per second so the LLM can reason about "no talking, just
a gasp here" and the fusion stage can weight channels independently.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import cache
from .config import Cancelled

AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
EMOTION_MODEL = "superb/wav2vec2-base-superb-er"

# AudioSet label substrings -> our buckets (matched case-insensitively).
TAG_BUCKETS = {
    "laughter": ["laughter", "giggle", "chuckle", "belly laugh", "snicker"],
    "gasp": ["gasp", "sigh", "breathing", "wheeze"],
    "scream": ["screaming", "shout", "yell", "bellow", "whoop"],
    "cheer": ["cheering", "applause", "crowd", "clapping"],
    "speech": ["speech", "conversation", "narration", "monologue", "male speaking", "female speaking", "whisper"],
    "music": ["music", "singing", "musical", "drum", "guitar", "piano", "synthesizer"],
    "silence": ["silence"],
}

EMOTION_LABELS = {"hap": "happy", "ang": "angry", "sad": "sad", "neu": "neutral"}


def _norm(x: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b - a < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def load_audio(wav: Path, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    import librosa

    y, sr = librosa.load(str(wav), sr=16000, mono=True)
    if max_seconds:
        y = y[: int(max_seconds * sr)]
    return y.astype(np.float32), sr


def _event_scores(y: np.ndarray, sr: int, window: float, hop_seconds: float,
                  device: str, on_progress=None) -> dict[str, list[float]]:
    """AST on overlapping windows, max-pooled back onto one-second buckets.

    Scores every AudioSet label (not a top-k slice) - a top-50 cut silently loses
    'Laughter' and 'Gasp' on music-heavy clips, which are exactly the signals the
    editor needs.
    """
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    extractor = AutoFeatureExtractor.from_pretrained(AST_MODEL)
    model = AutoModelForAudioClassification.from_pretrained(AST_MODEL).to(device).eval()
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    watch = {k: [i for i, l in id2label.items() if any(s in l for s in subs)]
             for k, subs in TAG_BUCKETS.items()}
    watch["speech"] += [i for i, l in id2label.items()
                        if l in {"speech", "child speech, kid speaking", "conversation"}]
    index_by_bucket = {k: np.array(sorted(set(v)), dtype=int) for k, v in watch.items() if v}

    n_sec = int(len(y) / sr)
    win = int(window * sr)
    hop = max(1, int(hop_seconds * sr))
    n_win = max(1, int(np.ceil(max(0, len(y) - win) / hop)) + 1)
    buckets = {k: np.zeros(n_sec) for k in TAG_BUCKETS}

    batch_size = 16
    with torch.no_grad():
        for start in range(0, n_win, batch_size):
            idxs = range(start, min(start + batch_size, n_win))
            chunks = []
            for i in idxs:
                chunk = y[i * hop: i * hop + win]
                if len(chunk) < win:
                    chunk = np.pad(chunk, (0, win - len(chunk)))
                chunks.append(chunk)
            inputs = extractor(chunks, sampling_rate=sr, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            probs = torch.sigmoid(model(**inputs).logits).cpu().numpy()  # multi-label
            for row, i in zip(probs, idxs):
                sec_lo = int(i * hop / sr)
                sec_hi = min(n_sec, sec_lo + int(window) + 1)
                for name, ids in index_by_bucket.items():
                    val = float(row[ids].max())
                    seg = buckets[name][sec_lo:sec_hi]
                    np.maximum(seg, val, out=seg)
            if start % 64 == 0:
                print(f"[audio]  AST window {start}/{n_win}", end="\r", flush=True)
            if on_progress is not None:
                on_progress(min(1.0, (start + batch_size) / max(1, n_win)))
    print(" " * 40, end="\r")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {k: v.tolist() for k, v in buckets.items()}


def _speech_emotion(y: np.ndarray, sr: int, device: str, on_progress=None) -> dict[str, list[float]]:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    extractor = AutoFeatureExtractor.from_pretrained(EMOTION_MODEL)
    model = AutoModelForAudioClassification.from_pretrained(EMOTION_MODEL).to(device).eval()
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    n_sec = int(len(y) / sr)
    out = {v: np.zeros(n_sec) for v in EMOTION_LABELS.values()}
    batch_size = 16
    with torch.no_grad():
        for s in range(0, n_sec, batch_size):
            chunks = []
            for t in range(s, min(s + batch_size, n_sec)):
                chunk = y[t * sr:(t + 1) * sr]
                if len(chunk) < sr:
                    chunk = np.pad(chunk, (0, sr - len(chunk)))
                chunks.append(chunk)
            inputs = extractor(chunks, sampling_rate=sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            probs = torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy()
            for row, t in zip(probs, range(s, min(s + batch_size, n_sec))):
                for idx, label in id2label.items():
                    key = EMOTION_LABELS.get(label)
                    if key:
                        out[key][t] = float(row[idx])
            if on_progress is not None:
                on_progress(min(1.0, (s + batch_size) / max(1, n_sec)))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {k: v.round(4).tolist() for k, v in out.items()}


def _librosa_features(y: np.ndarray, sr: int) -> dict[str, list[float]]:
    import librosa

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=512)[0]
    flux = np.abs(np.diff(librosa.amplitude_to_db(np.abs(librosa.stft(y, hop_length=512)), ref=np.max), axis=1)).mean(axis=0)
    frames_per_sec = sr / 512

    def per_sec(arr: np.ndarray) -> list[float]:
        n = int(len(y) / sr)
        out = []
        for t in range(n):
            seg = arr[int(t * frames_per_sec): int((t + 1) * frames_per_sec)]
            out.append(float(seg.mean()) if len(seg) else 0.0)
        return out

    db = 20 * np.log10(np.maximum(rms, 1e-6))
    return {
        "rms_db": [round(v, 2) for v in per_sec(db)],
        "centroid": [round(v, 1) for v in per_sec(cent)],
        "flux": [round(v, 3) for v in per_sec(flux)],
    }


def analyze_audio(wav: str | Path, out_json: str | Path, settings) -> dict:
    wav, out_json = Path(wav), Path(out_json)
    signature = {"stage": "audio", "max_seconds": settings.max_seconds,
                 "ast": settings.use_audio_model, "emotion": settings.use_speech_emotion,
                 "window": settings.ast_window, "hop": settings.ast_hop}
    if cache.fresh(out_json, **signature) and not settings.should_rerun("audio"):
        return json.loads(out_json.read_text(encoding="utf-8"))

    y, sr = load_audio(wav, settings.max_seconds)
    n_sec = int(len(y) / sr)
    if n_sec < 1:
        raise ValueError("audio too short to analyse")
    device = settings.resolve_audio_device()
    print(f"[audio] {n_sec}s of audio, torch device={device}")

    feats = _librosa_features(y, sr)
    events = {}

    def _ast_progress(frac: float) -> None:
        settings.report("listening for laughter, gasps, cheers", 40 + 18 * frac)

    def _emotion_progress(frac: float) -> None:
        settings.report("reading the emotion in the voice", 58 + 10 * frac)

    if settings.use_audio_model:
        try:
            events = _event_scores(y, sr, settings.ast_window, settings.ast_hop, device,
                                  on_progress=_ast_progress)
        except Cancelled:
            raise
        except Exception as exc:
            print(f"[audio] AST failed ({type(exc).__name__}: {str(exc)[:200]}) - falling back to librosa only")
    if settings.use_speech_emotion:
        try:
            events.update(_speech_emotion(y, sr, device, on_progress=_emotion_progress))
        except Cancelled:
            raise
        except Exception as exc:
            print(f"[audio] speech-emotion failed ({type(exc).__name__}: {str(exc)[:200]})")

    # Fill missing model channels with zeros so every row has the same shape.
    channels = ["laughter", "gasp", "scream", "cheer", "speech", "music", "silence",
                "happy", "angry", "sad", "neutral"]
    for c in channels:
        events.setdefault(c, [0.0] * n_sec)

    rows = []
    for t in range(n_sec):
        row = {"t": t}
        row.update({k: round(float(v[t]), 4) for k, v in events.items()})
        row.update({k: feats[k][t] for k in feats})
        rows.append(row)

    excite = audio_excitement(rows)
    data = {
        **cache.meta(**signature),
        "model": AST_MODEL if settings.use_audio_model else "librosa-only",
        "emotion_model": EMOTION_MODEL if settings.use_speech_emotion else None,
        "device": device,
        "per_second": rows,
        "excitement": [round(float(v), 4) for v in excite],
        "moments": top_moments(excite),
    }
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"[audio] {n_sec}s scored, {len(data['moments'])} hot moments")
    return data


def audio_excitement(rows: list[dict]) -> np.ndarray:
    """One 0..1 'the audio just did something' curve."""
    def col(name):
        return np.array([r.get(name, 0.0) for r in rows], dtype=float)

    event = np.maximum.reduce([
        col("laughter"),
        col("scream") * 1.1,
        col("gasp") * 1.2,
        col("cheer") * 0.8,
    ])
    emo = np.maximum(col("happy"), col("angry"))
    loud = _norm(col("rms_db"))
    bright = _norm(col("centroid"))
    mixed = 0.40 * _norm(event) + 0.22 * _norm(emo) + 0.25 * loud + 0.13 * bright
    return _norm(mixed)


def top_moments(scores, n: int = 10, pad: int = 8, min_gap: int = 15) -> list[dict]:
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks

    s = uniform_filter1d(np.asarray(scores, dtype=float), size=5)
    peaks, _ = find_peaks(s, distance=min_gap) if len(s) > min_gap else (np.array([]), {})
    best = sorted(peaks, key=lambda p: s[p], reverse=True)[:n]
    moments = [
        {"start": max(0, int(p) - pad), "end": int(p) + pad, "peak": int(p),
         "score": round(float(s[p]), 3)}
        for p in best
    ]
    return sorted(moments, key=lambda m: m["start"])


def save_plot(audio: dict, path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = audio["per_second"]
    t = [r["t"] for r in rows]
    plt.figure(figsize=(16, 4))
    plt.plot(t, audio["excitement"], label="excitement", color="#111")
    for key, color in (("laughter", "#e11"), ("speech", "#39f"), ("gasp", "#f90")):
        plt.plot(t, [r.get(key, 0) for r in rows], label=key, color=color, alpha=0.7, lw=0.9)
    for m in audio["moments"]:
        plt.axvspan(m["start"], m["end"], alpha=0.12, color="orange")
    plt.legend(loc="upper right", fontsize=8)
    plt.xlabel("second")
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120)
    plt.close()
    return path
