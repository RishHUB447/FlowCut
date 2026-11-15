"""Thin, predictable wrappers around ffmpeg/ffprobe."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .config import ffmpeg_bin, ffprobe_bin


def run(cmd: list[str], *, cwd: str | Path | None = None, quiet: bool = True) -> None:
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-25:]
        raise RuntimeError(
            "ffmpeg failed:\n  " + " ".join(str(c) for c in cmd) + "\n  " + "\n  ".join(tail)
        )


def probe(path: str | Path) -> dict:
    """Duration / resolution / fps / audio presence."""
    cmd = [
        ffprobe_bin(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()[:500]}")
    data = json.loads(proc.stdout or "{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    fps = 30.0
    if video and video.get("r_frame_rate") and "/" in video["r_frame_rate"]:
        num, den = video["r_frame_rate"].split("/")
        if float(den or 1) > 0:
            fps = float(num) / float(den or 1)

    duration = float(data.get("format", {}).get("duration") or 0.0)
    if not duration and video:
        duration = float(video.get("duration") or 0.0)

    return {
        "path": str(path),
        "duration": duration,
        "width": int(video["width"]) if video else 0,
        "height": int(video["height"]) if video else 0,
        "fps": fps,
        "has_audio": audio is not None,
        "has_video": video is not None,
    }


def extract_audio(video: str | Path, wav: str | Path, *, max_seconds: float | None = None,
                  sr: int = 16000) -> Path:
    """Mono 16 kHz wav, which every model downstream expects."""
    wav = Path(wav)
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video)]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(wav)]
    run(cmd)
    if not wav.exists() or wav.stat().st_size == 0:
        raise RuntimeError(f"audio extraction produced nothing for {video}")
    return wav


def cut_clip(video: str | Path, start: float, end: float, out: str | Path, *, crf: int = 20,
             height: int | None = None) -> Path:
    """Re-encode one cut. Stream copy would snap to keyframes and land on the wrong frames.

    Uses input seeking + an explicit duration: `-to` after `-ss` is ambiguous.
    """
    out = Path(out)
    duration = max(0.05, end - start)
    vf = ["-vf", f"scale=-2:{height},setsar=1"] if height else ["-vf", "setsar=1"]
    run([
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{duration:.3f}", "-i", str(video),
        *vf, "-r", "30",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
        str(out),
    ])
    return out


def concat_clips(clips: list[Path], out: str | Path, cwd: str | Path) -> Path:
    """All clips share encode settings, so the concat demuxer is safe and instant."""
    out = Path(out)
    list_file = Path(cwd) / f"{out.stem}_list.txt"
    list_file.write_text(
        "".join(f"file '{Path(c).name}'\n" for c in clips), encoding="utf-8"
    )
    run([ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
         "-f", "concat", "-safe", "0", "-i", list_file.name,
         "-c", "copy", out.name], cwd=cwd)
    return out
