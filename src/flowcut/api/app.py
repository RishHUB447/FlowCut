"""Local HTTP API + demo UI.

Run it with `flowcut serve` (or `uvicorn flowcut.api.app:app`). Swagger lives at /docs.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import DATA, MOODS, Settings, WEB_DIR
from ..director import detect_provider
from .jobs import TERMINAL, JobManager

ALLOWED_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
ALLOWED_PROVIDERS = {"auto", "pollinations", "gemini", "groq", "openai", "ollama",
                     "openrouter", "offline", "free", "keyless"}
MAX_UPLOAD_BYTES = 2 * 1024**3  # 2 GB
MAX_ANALYSE_SECONDS = 3 * 60 * 60

app = FastAPI(
    title="FlowCut",
    version=__version__,
    description="Long video in, YouTube Short out. Audio events + face reactions + "
                "transcript, arranged into a cut list by an LLM director.",
)
manager = JobManager()


def _music_tracks() -> int:
    from ..config import DEFAULT_MUSIC

    if not DEFAULT_MUSIC.exists():
        return 0
    return sum(1 for p in DEFAULT_MUSIC.rglob("*") if p.is_file())


@app.get("/api/health", tags=["system"])
def health() -> dict:
    settings = Settings()
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    return {
        "status": "ok",
        "version": __version__,
        "director": detect_provider(settings),
        "whisper_model": settings.whisper_model,
        "torch_device": device,
        "music_tracks": _music_tracks(),
        "active_jobs": manager.active(),
    }


@app.get("/api/options", tags=["system"])
def options() -> dict:
    settings = Settings()
    return {
        "providers": ["auto", "pollinations", "gemini", "groq", "openai", "offline"],
        "detected_provider": detect_provider(settings),
        "formats": [
            {"value": "horizontal", "label": "16:9 landscape"},
            {"value": "vertical", "label": "9:16 blurred fill"},
            {"value": "crop", "label": "9:16 crop to fill"},
        ],
        "moods": MOODS,
        "whisper_models": ["distil-large-v3", "large-v3", "medium"],
        "target_range": [20, 90],
    }


@app.post("/api/jobs", status_code=202, tags=["jobs"])
def create_job(
    file: UploadFile | None = File(None, description="video file to upload"),
    source: str | None = Form(None, description="absolute path to a video on this machine"),
    target: float = Form(45, description="target length in seconds"),
    format: str = Form("horizontal", description="horizontal | vertical | crop"),
    provider: str = Form("auto", description="auto | pollinations | gemini | groq | openai | offline"),
    force: bool = Form(False, description="ignore cached analysis (slow)"),
    reroll: bool = Form(False, description="ask the director for a new cut list only"),
    max_seconds: float | None = Form(None, description="analyse only the first N seconds"),
) -> dict:
    if not 10 <= float(target) <= 180:
        raise HTTPException(400, "target must be between 10 and 180 seconds")
    if format not in {"horizontal", "vertical", "crop"}:
        raise HTTPException(400, "format must be horizontal, vertical or crop")
    if str(provider).lower() not in ALLOWED_PROVIDERS:
        raise HTTPException(400, f"unknown director {provider!r}")
    if max_seconds is not None and not 10 <= float(max_seconds) <= MAX_ANALYSE_SECONDS:
        raise HTTPException(400, "max_seconds out of range")

    if file is not None and file.filename:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(400, f"unsupported file type {suffix}")
        uploads = DATA / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        tmp = uploads / f".incoming-{uuid.uuid4().hex[:8]}{suffix}"
        digest = hashlib.sha1()
        written = 0
        with tmp.open("wb") as handle:
            while chunk := file.file.read(4 << 20):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    handle.close()
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(413, "file too large (2 GB max)")
                digest.update(chunk)
                handle.write(chunk)
        # content-addressed: uploading the same file again reuses its analysis cache
        video = uploads / f"{digest.hexdigest()[:16]}{suffix}"
        if video.exists():
            tmp.unlink(missing_ok=True)
        else:
            os.replace(tmp, video)
        name = file.filename
    elif source:
        video = Path(source).expanduser()
        if not video.is_absolute():
            raise HTTPException(400, "give an absolute path")
        if not video.exists():
            raise HTTPException(404, f"no such file: {source}")
        if video.suffix.lower() not in ALLOWED_SUFFIXES:
            raise HTTPException(400, f"unsupported file type {video.suffix}")
        name = video.name
    else:
        raise HTTPException(400, "send a file or a source path")

    job = manager.submit(video, {
        "target": float(target), "format": format, "provider": provider,
        "force": bool(force), "reroll": bool(reroll),
        "max_seconds": float(max_seconds) if max_seconds else None,
    }, name=name)
    return job.public()


@app.get("/api/jobs", tags=["jobs"])
def list_jobs() -> list[dict]:
    return [job.public() for job in manager.list()]


@app.get("/api/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str, logs: bool = False) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    data = job.public()
    if logs:
        data["logs"] = job.logs[-250:]
    return data


@app.get("/api/jobs/{job_id}/video", tags=["jobs"])
def get_video(job_id: str) -> FileResponse:
    job = manager.get(job_id)
    if job is None or not job.output or not Path(job.output).exists():
        raise HTTPException(404, "no rendered video yet")
    return FileResponse(job.output, media_type="video/mp4", filename=f"flowcut-{job_id}.mp4")


@app.get("/api/jobs/{job_id}/thumb", tags=["jobs"])
def get_thumb(job_id: str) -> FileResponse:
    job = manager.get(job_id)
    if job is None or not job.thumb or not Path(job.thumb).exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(job.thumb, media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/cancel", status_code=202, tags=["jobs"])
def cancel_job(job_id: str) -> dict:
    """Stop a queued or running job at its next progress tick."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    if not manager.request_cancel(job):
        raise HTTPException(409, f"job already {job.status}")
    return job.public()


@app.post("/api/jobs/{job_id}/repeat", status_code=202, tags=["jobs"])
def repeat_job(job_id: str) -> dict:
    """Run a finished job again with the same source and options (cache reused)."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    source = Path(job.source)
    if not source.exists():
        raise HTTPException(410, "the source video is no longer on disk")
    new = manager.submit(source, dict(job.options), name=job.name)
    return new.public()


@app.delete("/api/jobs/{job_id}", tags=["jobs"])
def delete_job(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    if job.status not in TERMINAL:
        raise HTTPException(409, "job is still running")
    for path in (job.output, job.thumb):
        if path:
            Path(path).unlink(missing_ok=True)
    manager._jobs.pop(job_id, None)
    manager._save()
    return {"deleted": job_id}


class _NoCacheStatic(StaticFiles):
    """Small local assets: always revalidate so an update is not served stale."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["cache-control"] = "no-cache"
        return response


# static demo UI last, so /api and /docs win
app.mount("/", _NoCacheStatic(directory=str(WEB_DIR), html=True), name="web")


def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    import uvicorn

    uvicorn.run("flowcut.api.app:app", host=host, port=port, reload=reload)
