"""Stage orchestration: one video in, one Short out. Every stage is cached."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import audio, director, faces, fuse, render, timeline, transcribe
from .config import Settings, work_dir
from .ffmpeg_tools import extract_audio, probe

STAGES = ["audio_extract", "transcript", "audio", "faces", "fuse", "director", "render"]


def _banner(msg: str, t0: float | None = None) -> None:
    suffix = f"  ({time.time() - t0:.1f}s)" if t0 else ""
    print(f"\n=== {msg}{suffix} ===")


def _stage(label: str, path: Path, fn, timings: dict[str, float]):
    """Run a stage and record whether it hit the cache and how long it took."""
    before = path.stat().st_mtime if path.exists() else None
    t0 = time.time()
    result = fn()
    after = path.stat().st_mtime if path.exists() else None
    timings[label] = round(time.time() - t0, 1)
    state = "cached" if before is not None and before == after else "computed"
    print(f"[{label}] {state} in {timings[label]}s")
    return result


def run(video: str | Path, settings: Settings, *, out: str | Path | None = None,
        skip_faces: bool = False, plots: bool = True, on_stage=None) -> dict:
    video = Path(video).resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    wd = work_dir(video)
    started = time.time()
    timings: dict[str, float] = {}

    def mark(stage: str, pct: int) -> None:
        if on_stage:
            on_stage(stage, pct)

    info = probe(video)
    if not info.get("has_audio"):
        raise RuntimeError(
            f"{video.name} has no audio track - there is no speech to transcribe "
            "and no sound to cut on")
    if settings.max_seconds:
        info["duration"] = min(info["duration"], settings.max_seconds)
    print(f"FlowCut: {video.name}  {info['duration']:.1f}s  {info['width']}x{info['height']}  "
          f"work dir {wd}")

    mark("extracting audio", 3)
    _banner("1/6 audio")
    wav = _stage("audio_extract", wd / "audio.wav",
                 lambda: extract_audio(video, wd / "audio.wav",
                                       max_seconds=settings.max_seconds), timings)

    mark("transcribing speech", 8)
    _banner("2/6 transcript")
    transcript = _stage("transcript", wd / "transcript.json",
                        lambda: transcribe.transcribe(wav, wd / "transcript.json", settings),
                        timings)
    print(f"[transcript] {len(transcript['words'])} words, "
          f"{len(transcript['sentences'])} sentences, "
          f"{sum(1 for s in transcript['sentences'] if s.get('soft_start'))} soft starts")

    mark("listening for laughter, gasps, cheers", 40)
    _banner("3/6 audio events + speech emotion")
    audio_data = _stage("audio", wd / "audio_scores.json",
                        lambda: audio.analyze_audio(wav, wd / "audio_scores.json", settings),
                        timings)
    if plots:
        try:
            audio.save_plot(audio_data, wd / "audio_scores.png")
        except Exception as exc:
            print(f"[audio] plot skipped ({exc})")

    mark("reading faces", 68)
    faces_data = None
    if skip_faces:
        timings["faces"] = 0.0
        print("[faces] skipped (--no-faces)")
    else:
        _banner("4/6 face reactions")
        faces_data = _stage("faces", wd / "face_scores.json",
                            lambda: faces.analyze_faces(video, wd / "face_scores.json",
                                                        settings), timings)
        if plots:
            try:
                faces.save_plot(faces_data, wd / "face_scores.png")
            except Exception as exc:
                print(f"[faces] plot skipped ({exc})")
        frames_dir = wd / "face_frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir, ignore_errors=True)

    mark("fusing signals", 84)
    _banner("5/6 fusion")
    t0 = time.time()
    signals = fuse.build(wd / "audio_scores.json",
                         wd / "face_scores.json" if faces_data else None,
                         wd / "transcript.json", wd / "signals.json", settings)
    timings["fuse"] = round(time.time() - t0, 1)
    print(f"[fuse] talking {signals['summary']['talking_pct']}% of seconds, "
          f"face {signals['summary']['face_pct']}%, "
          f"{len(signals['windows'])} windows in {timings['fuse']}s")

    mark("director is choosing moments", 88)
    _banner("6/6 director + render")
    t0 = time.time()
    director_data = director.direct(info, transcript, signals, settings,
                                    wd / "director.json", wd / "llm_cache")
    timings["director"] = round(time.time() - t0, 1)
    cuts = timeline.resolve(director_data["raw_cuts"], transcript["sentences"], settings)
    if not cuts:
        raise RuntimeError("director produced no usable cuts")

    total = sum(c["duration"] for c in cuts)
    print(f"[director] {len(cuts)} cuts, {total:.1f}s total "
          f"({director_data['provider']}) in {timings['director']}s")
    for c in cuts:
        print(f"   {_mmss(c['start'])}-{_mmss(c['end'])} ({c['duration']:.1f}s) "
              f"[{c['mood']:12s}] {c['role']:6s} {c['text'][:70]}")

    (wd / "cuts.json").write_text(json.dumps({
        "video": str(video),
        "provider": director_data["provider"],
        "llm_error": director_data["llm_error"],
        "total": round(total, 2),
        "target": settings.target_seconds,
        "vertical": settings.vertical,
        "cuts": cuts,
    }, indent=1), encoding="utf-8")

    mark("cutting and rendering", 93)
    out_path = Path(out) if out else wd / "final.mp4"
    t0 = time.time()
    report = render.render(video, cuts, transcript, settings, out_path, wd / "render")
    timings["render"] = round(time.time() - t0, 1)
    mark("done", 100)

    elapsed = time.time() - started
    analysis = sum(v for k, v in timings.items() if k != "render")
    summary = {
        "video": str(video),
        "output": str(out_path),
        "duration": report["duration"],
        "cuts": len(cuts),
        "provider": director_data["provider"],
        "elapsed_s": round(elapsed, 1),
        "stage_seconds": timings,
        "analysis_s": round(analysis, 1),
        "analysed_seconds": signals["summary"]["seconds"],
        "realtime_factor": round(signals["summary"]["seconds"] / max(0.1, elapsed), 1),
        "stages": {
            "seconds_analysed": signals["summary"]["seconds"],
            "words": len(transcript["words"]),
            "face_pct": signals["summary"]["face_pct"],
        },
        "render": report,
    }
    (wd / "run_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print("\n[timings] " + "  ".join(f"{k}={v}s" for k, v in timings.items()))
    _banner(f"done in {elapsed:.0f}s -> {out_path}")
    return summary


def _mmss(t: float) -> str:
    t = max(0, int(round(t)))
    return f"{t // 60:02d}:{t % 60:02d}"
