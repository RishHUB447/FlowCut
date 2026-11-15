"""Render: cut, join, music bed per mood, burned-in captions, loudness normalised."""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import pysubs2

from .config import ffmpeg_bin
from .ffmpeg_tools import concat_clips, cut_clip, probe, run

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}


def _font() -> str:
    return "Arial" if os.name == "nt" else "DejaVu Sans"


def group_words(words: list[dict], *, max_words: int = 4, max_dur: float = 2.4,
                max_gap: float = 0.55) -> list[list[dict]]:
    lines: list[list[dict]] = []
    current: list[dict] = []
    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            span = w["end"] - current[0]["start"]
            if len(current) >= max_words or span > max_dur or gap > max_gap:
                lines.append(current)
                current = []
        current.append(w)
    if current:
        lines.append(current)
    return lines


def build_captions(cuts: list[dict], transcript: dict, out_path: Path,
                   width: int, height: int) -> Path:
    subs = pysubs2.SSAFile()
    subs.info.update({
        "PlayResX": str(width),
        "PlayResY": str(height),
        # smart wrapping: long lines wrap inside the frame instead of running off it
        "WrapStyle": "0",
        "ScaledBorderAndShadow": "yes",
    })
    vertical = height > width
    size = int(height * (0.043 if vertical else 0.055))
    margin = int(height * (0.13 if vertical else 0.055))
    side = int(width * (0.06 if vertical else 0.04))
    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname=_font(),
        fontsize=size,
        bold=True,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        outlinecolor=pysubs2.Color(0, 0, 0, 0),
        borderstyle=1,
        outline=max(2, round(size / 12)),
        shadow=0,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=side,
        marginr=side,
        marginv=margin,
    )

    words = transcript["words"]
    acc = 0.0
    prev_end = 0.0
    for cut in cuts:
        # keep words that only partly fall inside the cut (clamped to it) - dropping
        # them leaves a hole in the caption at the cut boundary
        shifted = []
        for w in words:
            if w["end"] <= cut["start"] or w["start"] >= cut["end"]:
                continue
            start = max(w["start"], cut["start"])
            end = min(w["end"], cut["end"])
            if end <= start:
                continue
            shifted.append({"word": w["word"], "start": start - cut["start"] + acc,
                            "end": end - cut["start"] + acc})
        for line in group_words(shifted):
            # never let two caption lines be on screen at once
            start = max(prev_end + 0.02, line[0]["start"] - 0.04, 0.0)
            end = max(line[-1]["end"] + 0.08, start + 0.35)
            prev_end = end
            text = " ".join(w["word"] for w in line).upper()
            text = text.replace(" ,", ",").replace(" .", ".")
            event = pysubs2.SSAEvent(start=int(start * 1000), end=int(end * 1000), text=text)
            event.style = "Default"
            subs.append(event)
        acc += cut["duration"]
    out_path.write_text(subs.to_string("ass"), encoding="utf-8")
    return out_path


def build_music(cuts: list[dict], music_dir: Path, out_wav: Path, render_dir: Path) -> Path | None:
    """One continuous bed, cut-aligned so every segment keeps its own mood."""
    if not music_dir or not Path(music_dir).exists():
        return None
    tracks_by_mood: dict[str, list[Path]] = {}
    for mood_dir in Path(music_dir).iterdir():
        if not mood_dir.is_dir():
            continue
        files = [f for f in mood_dir.iterdir() if f.suffix.lower() in AUDIO_EXT]
        if files:
            tracks_by_mood[mood_dir.name.lower()] = sorted(files)
    if not tracks_by_mood:
        print(f"[render] no music files under {music_dir} - rendering without a music bed")
        return None
    fallback_pool = [f for files in tracks_by_mood.values() for f in files]

    pieces: list[Path] = []
    # seeded by the cut list: the same edit renders the same bed, a reroll does not
    seed = "|".join(f"{c.get('start', 0):.2f}-{c.get('end', 0):.2f}-{c.get('mood', '')}" for c in cuts)
    rng = random.Random(seed)
    for i, cut in enumerate(cuts):
        dur = max(0.2, cut["duration"])
        piece = render_dir / f"music_{i:02d}.wav"
        pool = tracks_by_mood.get(str(cut.get("mood", "")).lower()) or fallback_pool
        track = rng.choice(pool)
        run([ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
             "-stream_loop", "-1", "-i", str(track), "-t", f"{dur:.3f}",
             "-ar", "44100", "-ac", "2", str(piece)])
        pieces.append(piece)

    list_file = render_dir / "music_list.txt"
    list_file.write_text("".join(f"file '{p.name}'\n" for p in pieces), encoding="utf-8")
    run([ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
         "-f", "concat", "-safe", "0", "-i", list_file.name, "-c", "copy", out_wav.name],
        cwd=render_dir)
    return out_wav


def render(video: str | Path, cuts: list[dict], transcript: dict, settings,
           out_path: str | Path, render_dir: str | Path) -> dict:
    video = Path(video)
    render_dir = Path(render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    info = probe(video)

    clips: list[Path] = []
    for i, cut in enumerate(cuts):
        print(f"[render] cut {i + 1}/{len(cuts)}  {cut['start']:.1f}-{cut['end']:.1f}s  {cut['mood']}")
        clips.append(cut_clip(video, cut["start"], cut["end"], render_dir / f"clip_{i:02d}.mp4",
                              crf=settings.crf))

    joined = concat_clips(clips, render_dir / "joined.mp4", cwd=render_dir)

    if settings.vertical:
        out_w, out_h = 1080, 1920
    else:
        out_w, out_h = info["width"], info["height"]
    captions = build_captions(cuts, transcript, render_dir / "captions.ass", out_w, out_h)

    music = build_music(cuts, Path(settings.music_dir), render_dir / "music.wav", render_dir)

    filters = []
    if settings.vertical and settings.vertical_mode == "crop":
        # fill the frame and lose whatever is outside the 9:16 window
        filters.append(f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                       f"crop={out_w}:{out_h},setsar=1,ass={captions.name}[v]")
    elif settings.vertical:
        # keep the whole source readable: blurred fill behind a centred picture
        filters.append(
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=28[bgb];"
            f"[fg]scale={out_w}:-2[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1,ass={captions.name}[v]"
        )
    else:
        filters.append(f"[0:v]ass={captions.name}[v]")

    if music is not None:
        filters.append("[0:a]asplit=2[voice][sc]")
        filters.append("[1:a]volume=0.32[bed]")
        filters.append("[bed][sc]sidechaincompress=threshold=0.03:ratio=12:attack=15:release=350[ducked]")
        filters.append("[voice][ducked]amix=inputs=2:duration=first:normalize=0[mixed]")
        filters.append("[mixed]loudnorm=I=-16:TP=-1.5:LRA=11[outa]")
    else:
        filters.append("[0:a]loudnorm=I=-16:TP=-1.5:LRA=11[outa]")

    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", joined.name]
    if music is not None:
        cmd += ["-i", music.name]
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[v]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(settings.crf),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart", "-t", f"{sum(c['duration'] for c in cuts):.3f}",
        out_path.name,
    ]
    print(f"[render] burning captions{' + music bed' if music else ''} ...")
    run(cmd, cwd=render_dir)
    rendered = render_dir / out_path.name
    if rendered.resolve() != out_path.resolve():
        shutil.copy2(rendered, out_path)

    final = probe(out_path)
    expected = sum(c["duration"] for c in cuts)
    report = {
        "output": str(out_path),
        "duration": round(final["duration"], 2),
        "expected_duration": round(expected, 2),
        "resolution": f"{final['width']}x{final['height']}",
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "n_cuts": len(cuts),
        "music": bool(music),
        "captions": str(captions),
        "drift": round(final["duration"] - expected, 3),
    }
    (render_dir / "render_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[render] done: {out_path} ({report['duration']}s, {report['size_mb']} MB)")
    return report
