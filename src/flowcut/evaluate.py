"""Evaluate the individual models on a real video, before trusting the LLM layer.

No ground-truth labels are needed for the questions that actually matter here:
  * does the face detector see the face, and how often does the cheap baseline fail?
  * does the audio model fire where a human would hear something?
  * does the fused curve agree with the audio it came from?
  * does the editor cut exactly where it is told, with captions on screen?
  * do the final cuts land on sentence boundaries?
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import audio as audio_mod
from . import faces as faces_mod
from . import fuse as fuse_mod
from . import render as render_mod
from . import transcribe as transcribe_mod
from .config import Settings, work_dir
from .ffmpeg_tools import extract_audio, probe


def _pct(cond) -> float:
    cond = np.asarray(cond, dtype=bool)
    return round(100.0 * float(cond.mean()) if cond.size else 0.0, 1)


def evaluate(video: str | Path, settings: Settings, *, minutes: float = 3.0,
             sample_frames: int = 150) -> dict:
    video = Path(video).resolve()
    wd = work_dir(video)
    settings.max_seconds = minutes * 60
    info = probe(video)
    report: dict = {}

    print(f"[eval] {video.name} - first {minutes:g} min")
    t0 = time.time()
    wav = extract_audio(video, wd / "audio.wav", max_seconds=settings.max_seconds)
    # eval keeps its own cache files so a full-length run is never silently reused
    transcript = transcribe_mod.transcribe(wav, wd / "eval_transcript.json", settings)
    audio = audio_mod.analyze_audio(wav, wd / "eval_audio_scores.json", settings)

    report["transcript"] = _eval_transcript(transcript, settings.max_seconds or info["duration"])
    report["audio"] = _eval_audio(audio)
    faces = None
    try:
        faces = faces_mod.analyze_faces(video, wd / "eval_face_scores.json", settings)
        report["faces"] = dict(faces["stats"], detector=faces["detector"],
                               sample_fps=faces["sample_fps"])
    except Exception as exc:
        report["faces"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[eval] face stage failed: {exc}")

    signals = fuse_mod.build(wd / "eval_audio_scores.json",
                             wd / "eval_face_scores.json" if faces else None,
                             wd / "eval_transcript.json", wd / "eval_signals.json", settings)
    report["fusion"] = _eval_fusion(signals, audio, faces)

    report["face_detectors"] = _compare_detectors(video, settings, sample_frames)
    report["editor"] = _eval_editor(video, transcript, settings, wd)

    cuts_path = wd / "cuts.json"
    main_transcript = wd / "transcript.json"
    if cuts_path.exists():
        # cuts may span the whole video; compare against the full transcript
        source = transcript
        if main_transcript.exists():
            source = json.loads(main_transcript.read_text(encoding="utf-8"))
        report["cut_alignment"] = _eval_cut_alignment(cuts_path, source)

    report["total_seconds"] = round(time.time() - t0, 1)
    (wd / "eval_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _eval_transcript(transcript: dict, duration: float) -> dict:
    words = transcript["words"]
    sentences = transcript["sentences"]
    if not words:
        return {"error": "no words"}
    covered = sum(w["end"] - w["start"] for w in words)
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(len(words) - 1)]
    return {
        "words": len(words),
        "sentences": len(sentences),
        "words_per_second": round(len(words) / max(1.0, duration), 2),
        "speech_coverage_pct": round(100 * covered / max(1.0, duration), 1),
        "longest_pause_s": round(max(gaps) if gaps else 0.0, 2),
        "avg_sentence_words": round(np.mean([s["n_words"] for s in sentences]), 1) if sentences else 0,
        "language": transcript.get("language"),
    }


def _eval_audio(audio: dict) -> dict:
    rows = audio["per_second"]
    exc = np.array(audio["excitement"])
    laugh = np.array([r.get("laughter", 0) for r in rows])
    speech = np.array([r.get("speech", 0) for r in rows])
    rms = np.array([r.get("rms_db", 0) for r in rows])
    gasp = np.array([r.get("gasp", 0) for r in rows])
    scream = np.array([r.get("scream", 0) for r in rows])
    happy = np.array([r.get("happy", 0) for r in rows])
    angry = np.array([r.get("angry", 0) for r in rows])
    corr = 0.0
    if len(rms) > 3 and exc.std() > 0 and rms.std() > 0:
        corr = float(np.corrcoef(exc, rms)[0, 1])
    top = sorted(audio["moments"], key=lambda m: m["score"], reverse=True)[:3]
    return {
        "model": audio.get("model"),
        "emotion_model": audio.get("emotion_model"),
        "device": audio.get("device"),
        "seconds_scored": len(rows),
        "speech_pct": _pct(speech > 0.3),
        "laughter_pct": _pct(laugh > 0.2),
        "gasp_pct": _pct(gasp > 0.2),
        "scream_pct": _pct(scream > 0.2),
        "happy_speech_pct": _pct(happy > 0.4),
        "angry_speech_pct": _pct(angry > 0.4),
        "corr_excitement_vs_loudness": round(corr, 2),
        "top_moments_mmss": ", ".join(
            f"{int(m['start']) // 60:02d}:{int(m['start']) % 60:02d} ({m['score']:.2f})" for m in top
        ),
    }


def _eval_fusion(signals: dict, audio: dict, faces: dict | None) -> dict:
    rows = signals["per_second"]
    exc = np.array([r["excitement"] for r in rows])
    a = np.array([r["audio"] for r in rows])
    corr_audio = float(np.corrcoef(exc, a)[0, 1]) if len(rows) > 3 and a.std() > 0 else 0.0
    corr_face = None
    if faces:
        f = np.array([r["face"] for r in rows])
        if f.std() > 0 and exc.std() > 0:
            corr_face = round(float(np.corrcoef(exc, f)[0, 1]), 2)
    windows = signals["windows"]
    return {
        "windows": len(windows),
        "window_coverage_pct": round(
            100 * sum(w["end"] - w["start"] for w in windows) / max(1, len(rows)), 1),
        "corr_excitement_vs_audio": round(corr_audio, 2),
        "corr_excitement_vs_face": corr_face,
        "mean_window_score": round(float(np.mean([w["score"] for w in windows])), 2) if windows else 0,
        "dead_air_pct": round(100 - signals["summary"]["talking_pct"], 1),
    }


def _compare_detectors(video: Path, settings: Settings, sample_frames: int) -> dict:
    """Haar (the original) vs YuNet (what we ship) on the same frames."""
    frame_dir = work_dir(video) / "eval_frames"
    try:
        count, _ = faces_mod.extract_frames(video, frame_dir, 1.0, settings.max_seconds)
    except Exception as exc:
        return {"error": str(exc)}
    import cv2

    files = sorted(frame_dir.glob("f_*.jpg"))
    step = max(1, len(files) // max(1, sample_frames))
    files = files[::step][:sample_frames]
    out: dict = {}
    for kind in ("haar", "yunet"):
        try:
            analyzer = faces_mod.FaceAnalyzer(kind, settings.max_faces)
        except Exception as exc:
            out[kind] = {"error": str(exc)}
            continue
        hits = 0
        t0 = time.time()
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            if analyzer.detect(img):
                hits += 1
        elapsed = time.time() - t0
        out[kind] = {
            "frames": len(files),
            "detect_rate_pct": round(100 * hits / max(1, len(files)), 1),
            "ms_per_frame": round(1000 * elapsed / max(1, len(files)), 1),
        }
    shutil.rmtree(frame_dir, ignore_errors=True)
    if "haar" in out and "yunet" in out and "detect_rate_pct" in out["haar"]:
        out["yunet_advantage_pp"] = round(
            out["yunet"].get("detect_rate_pct", 0) - out["haar"].get("detect_rate_pct", 0), 1)
    return out


def _eval_editor(video: Path, transcript: dict, settings: Settings, wd: Path) -> dict:
    """Cut to a known interval and check the file matches to the frame."""
    duration = probe(video)["duration"]
    a, b = 0.0, min(6.0, duration)
    c, d = max(0.0, min(duration - 8, duration / 2)), max(0.0, min(duration - 8, duration / 2)) + 6.0
    cuts = [
        {"index": 0, "start": round(a, 2), "end": round(b, 2), "duration": round(b - a, 2),
         "mood": "hype", "role": "hook", "why": "eval", "text": ""},
        {"index": 1, "start": round(c, 2), "end": round(d, 2), "duration": round(d - c, 2),
         "mood": "funny", "role": "build", "why": "eval", "text": ""},
    ]
    render_dir = wd / "eval_render"
    try:
        rep = render_mod.render(video, cuts, transcript, settings, render_dir / "eval.mp4",
                                render_dir)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    captions = Path(rep["captions"])
    events = captions.read_text(encoding="utf-8").count("Dialogue:") if captions.exists() else 0
    return {
        "expected_duration": rep["expected_duration"],
        "rendered_duration": rep["duration"],
        "drift_s": rep["drift"],
        "caption_events": events,
        "resolution": rep["resolution"],
        "size_mb": rep["size_mb"],
        "music_bed": rep["music"],
    }


def _eval_cut_alignment(cuts_path: Path, transcript: dict) -> dict:
    """Every cut should start and end exactly on a sentence boundary."""
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))["cuts"]
    starts = {round(s["start"], 2) for s in transcript["sentences"]}
    ends = {round(s["end"], 2) for s in transcript["sentences"]}

    def close(t: float, pool: set[float], tol: float = 0.35) -> bool:
        return any(abs(t - p) <= tol for p in pool)

    aligned = sum(1 for c in cuts if close(c["start"], starts) and close(c["end"], ends))
    return {
        "cuts": len(cuts),
        "sentence_aligned_pct": round(100 * aligned / max(1, len(cuts)), 1),
        "total_duration": round(sum(c["duration"] for c in cuts), 1),
    }
