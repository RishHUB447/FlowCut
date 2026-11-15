"""Fusion: turn seconds of noise into a ranked set of candidate windows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _robust(x: np.ndarray, lo: float = 3.0, hi: float = 97.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b - a < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def _smooth(x: np.ndarray, size: int = 3) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(np.asarray(x, dtype=float), size=max(1, size))


def fuse(audio: dict, faces: dict | None, transcript: dict, top_windows: int = 14,
         peak_distance: int = 6, window_pad: float = 7.0) -> dict:
    rows_audio = audio["per_second"]
    n = len(rows_audio)
    faces = faces or {"per_second": []}
    rows_face = {int(r["t"]): r for r in faces.get("per_second", [])}

    def acol(name: str) -> np.ndarray:
        return np.array([r.get(name, 0.0) for r in rows_audio], dtype=float)

    def fcol(name: str) -> np.ndarray:
        return np.array([rows_face.get(t, {}).get(name, 0.0) for t in range(n)], dtype=float)

    # words per second = talking speed, also a "dead air" detector
    wps = np.zeros(n)
    for s in transcript.get("sentences", []):
        span = max(0.5, s["end"] - s["start"])
        lo, hi = int(s["start"]), min(n, int(s["end"]) + 1)
        if hi > lo:
            wps[lo:hi] = max(wps[lo:hi].max() if wps[lo:hi].size else 0, s["n_words"] / span)

    event = np.maximum.reduce([acol("laughter"), acol("scream"), acol("gasp") * 1.2, acol("cheer") * 0.7])
    speech_emotion = np.maximum(acol("happy"), acol("angry"))
    voice = np.maximum(acol("speech"), _robust(wps) * 0.8)
    face_presence = fcol("face")
    reaction = np.maximum(fcol("surprise"), fcol("fear"), fcol("happiness") * 0.7)

    audio_excite = (0.42 * _robust(event) + 0.22 * _robust(speech_emotion)
                    + 0.24 * _robust(acol("rms_db")) + 0.12 * _robust(acol("centroid")))
    face_excite = _robust(reaction) * (0.4 + 0.6 * face_presence)
    talk = _robust(wps)

    excitement = 0.60 * audio_excite + 0.25 * face_excite + 0.15 * talk
    excitement = _smooth(excitement, 3)

    per_second = []
    for t in range(n):
        per_second.append({
            "t": t,
            "excitement": round(float(excitement[t]), 3),
            "audio": round(float(audio_excite[t]), 3),
            "face": round(float(face_excite[t]), 3),
            "talk": round(float(talk[t]), 3),
            "speech": round(float(voice[t]), 3),
            "reaction": round(float(reaction[t]), 3),
            "laughter": round(float(acol("laughter")[t]), 3),
            "gasp": round(float(acol("gasp")[t]), 3),
            "mood_hint": _mood_hint(
                laughter=float(acol("laughter")[t]),
                scream=float(acol("scream")[t]),
                angry=float(acol("angry")[t]),
                surprise=float(reaction[t]),
                fear=float(fcol("fear")[t]),
                sad=float(acol("sad")[t]),
            ),
        })

    # a 3 minute clip needs a handful of hot zones, a 40 minute one needs more
    if not top_windows:
        top_windows = min(18, max(6, round(n / 40)))
    windows = _windows(excitement, n, top_windows, peak_distance, window_pad)
    return {
        "per_second": per_second,
        "windows": windows,
        "summary": {
            "seconds": n,
            "talking_pct": round(100 * float(np.mean(voice > 0.35)), 1),
            "face_pct": round(100 * float(np.mean(face_presence > 0)), 1),
            "peak_excitement": round(float(excitement.max()), 3) if n else 0.0,
            "mean_excitement": round(float(excitement.mean()), 3) if n else 0.0,
        },
    }


def _mood_hint(*, laughter: float, scream: float, angry: float, surprise: float,
               fear: float, sad: float) -> str:
    if laughter > 0.22:
        return "funny"
    if scream > 0.25 or angry > 0.5:
        return "hype"
    if surprise > 0.55 or fear > 0.4:
        return "suspense"
    if sad > 0.5:
        return "tense"
    return "chill"


def _windows(excitement: np.ndarray, n: int, top_n: int, distance: int, pad: float) -> list[dict]:
    from scipy.signal import find_peaks

    sm = _smooth(excitement, 5)
    if n <= distance or sm.max() <= 0:
        return [{"start": 0, "end": min(n, 30), "score": 0.0}]
    peaks, _ = find_peaks(sm, distance=distance, height=np.percentile(sm, 55))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(sm))])
    ranked = sorted(peaks, key=lambda p: sm[p], reverse=True)[:top_n]
    out: list[dict] = []
    for p in sorted(ranked):
        start = max(0.0, p - pad)
        end = min(float(n), p + pad)
        out.append({"start": start, "end": end, "peak": int(p), "score": round(float(sm[p]), 3)})
    return _merge(out)


def _merge(windows: list[dict]) -> list[dict]:
    if not windows:
        return []
    merged = [dict(windows[0])]
    for w in windows[1:]:
        if w["start"] <= merged[-1]["end"] - 1:
            merged[-1]["end"] = max(merged[-1]["end"], w["end"])
            if w["score"] > merged[-1]["score"]:
                merged[-1]["score"] = w["score"]
                merged[-1]["peak"] = w["peak"]
        else:
            merged.append(dict(w))
    for w in merged:
        w["start"], w["end"] = round(w["start"], 1), round(w["end"], 1)
    return merged


def build(audio_path: Path, faces_path: Path | None, transcript_path: Path,
          out_path: Path, settings) -> dict:
    audio = json.loads(Path(audio_path).read_text(encoding="utf-8"))
    faces = json.loads(Path(faces_path).read_text(encoding="utf-8")) if faces_path and Path(faces_path).exists() else None
    transcript = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    data = fuse(audio, faces, transcript, settings.top_windows, settings.peak_distance)
    Path(out_path).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"[fuse] {data['summary']['seconds']}s, {len(data['windows'])} candidate windows, "
          f"peak {data['summary']['peak_excitement']}")
    return data
