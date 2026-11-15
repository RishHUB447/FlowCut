"""Paths, ffmpeg discovery and tunable settings."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]  # src/flowcut/config.py -> repo root

try:  # optional, but .env keeps API keys out of the shell
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass

WORK = Path(os.getenv("FLOWCUT_WORK", ROOT / "work"))
MODELS_DIR = Path(os.getenv("FLOWCUT_MODELS", ROOT / "models"))
DATA = Path(os.getenv("FLOWCUT_DATA", ROOT / "data"))
DEFAULT_MUSIC = Path(os.getenv("FLOWCUT_MUSIC", ROOT / "assets" / "music"))
WEB_DIR = Path(__file__).resolve().parent / "web"

MOODS = ["tense", "suspense", "hype", "funny", "chill", "motivational", "horror"]


class Cancelled(Exception):
    """Raised out of a stage when the user cancels a run."""


def _local_tool(name: str) -> Path:
    exe = name + (".exe" if os.name == "nt" else "")
    return ROOT / "tools" / "ffmpeg" / "bin" / exe


def ffmpeg_bin() -> str:
    env = os.getenv("FFMPEG_BIN")
    if env and Path(env).exists():
        return env
    if _local_tool("ffmpeg").exists():
        return str(_local_tool("ffmpeg"))
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "ffmpeg not found. Put a build in tools/ffmpeg/bin/ or set FFMPEG_BIN."
    )


def ffprobe_bin() -> str:
    env = os.getenv("FFPROBE_BIN")
    if env and Path(env).exists():
        return env
    if _local_tool("ffprobe").exists():
        return str(_local_tool("ffprobe"))
    found = shutil.which("ffprobe")
    if found:
        return found
    raise RuntimeError(
        "ffprobe not found. Put a build in tools/ffmpeg/bin/ or set FFPROBE_BIN."
    )


@dataclass
class Settings:
    """Everything tunable in one place. Overridden by CLI flags."""

    # transcript
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "distil-large-v3"))
    whisper_device: str = field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "auto"))
    whisper_compute: str = field(default_factory=lambda: os.getenv("WHISPER_COMPUTE", "auto"))
    max_seconds: float | None = None  # analyse only the first N seconds (debug)

    # audio
    use_audio_model: bool = True
    use_speech_emotion: bool = True
    audio_device: str = field(default_factory=lambda: os.getenv("TORCH_DEVICE", "auto"))
    ast_window: float = 3.0  # seconds of audio per AST tag window
    ast_hop: float = 2.0  # stride between AST windows; 1.0 = per-second, 2.0 = half the CPU

    # faces
    face_fps: float = 2.0
    face_detector: str = "yunet"  # yunet | haar
    max_faces: int = 2

    # fusion
    top_windows: int | None = None  # None = scale with video length
    peak_distance: int = 6

    # director
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))
    llm_model: str | None = None
    target_seconds: float = 45.0
    max_cuts: int = 8
    min_cut: float = 3.0
    max_cut: float = 12.0

    # render
    music_dir: Path = DEFAULT_MUSIC
    vertical: bool = False
    vertical_mode: str = "pad"  # pad = blurred 9:16 background, crop = fill and cut
    crf: int = 20

    # stage control
    force: bool = False
    force_stages: set[str] = field(default_factory=set)

    # wired by the caller: progress reporting and cooperative cancellation
    on_progress: Callable[[str, int], None] | None = field(
        default=None, repr=False, compare=False)
    on_tick: Callable[[], bool] | None = field(default=None, repr=False, compare=False)

    def should_rerun(self, stage: str) -> bool:
        return self.force or stage in self.force_stages

    def report(self, stage: str, pct: float) -> None:
        """Push progress from inside a long stage; raises Cancelled if asked to stop.

        Stages call this in their inner loops, so one hook covers both a live
        progress bar for hour-long podcasts and a cancel that lands mid-analysis.
        """
        if self.on_tick is not None and self.on_tick():
            raise Cancelled("cancelled by user")
        if self.on_progress is not None:
            self.on_progress(stage, max(0, min(100, int(pct))))

    def resolve_audio_device(self) -> str:
        if self.audio_device != "auto":
            return self.audio_device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


def video_slug(path: Path) -> str:
    return path.stem.replace(" ", "_")[:80]


def work_dir(video: Path) -> Path:
    d = WORK / video_slug(video)
    d.mkdir(parents=True, exist_ok=True)
    return d
