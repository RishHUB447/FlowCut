"""Background job queue for the local API.

One worker thread and one video at a time, on purpose: the pipeline is CPU/GPU
bound and two simultaneous encodes on an 8 GB card is how demos die.
"""
from __future__ import annotations

import contextlib
import io
import json
import queue
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import pipeline
from ..config import DATA, Cancelled, Settings, work_dir
from ..ffmpeg_tools import ffmpeg_bin, run as ff_run

TERMINAL = ("done", "error", "cancelled")


def settings_for(options: dict) -> Settings:
    """Map API/UI options onto pipeline settings."""
    s = Settings()
    s.target_seconds = float(options.get("target", 45))
    layout = str(options.get("format", "horizontal"))
    s.vertical = layout in ("vertical", "crop")
    s.vertical_mode = "crop" if layout == "crop" else "pad"
    provider = options.get("provider")
    if provider and provider != "auto":
        s.llm_provider = provider
    if options.get("max_seconds"):
        s.max_seconds = float(options["max_seconds"])
    if options.get("whisper_model"):
        s.whisper_model = str(options["whisper_model"])
    if options.get("face_fps"):
        s.face_fps = float(options["face_fps"])
    if options.get("force"):
        s.force = True
    if options.get("reroll"):
        s.force_stages = {"director"}
    return s


@dataclass
class Job:
    id: str
    name: str
    source: str
    options: dict
    output: str | None = None
    thumb: str | None = None
    status: str = "queued"
    stage: str = "queued"
    pct: int = 0
    created: float = field(default_factory=time.time)
    finished: float | None = None
    error: str | None = None
    cuts: list = field(default_factory=list)
    summary: dict | None = None
    cancel_requested: bool = False
    logs: list = field(default_factory=list, repr=False)

    def public(self) -> dict:
        data = asdict(self)
        data.pop("logs", None)
        data.pop("source", None)  # local filesystem detail stays on the server
        data["source_name"] = self.name
        data["has_video"] = bool(self.output and Path(self.output).exists())
        data["has_thumb"] = bool(self.thumb and Path(self.thumb).exists())
        data["elapsed"] = round((self.finished or time.time()) - self.created, 1)
        return data


class JobManager:
    def __init__(self, data_dir: Path | str = DATA, *, autostart: bool = True):
        self.data_dir = Path(data_dir)
        self.outputs = self.data_dir / "outputs"
        self.thumbs = self.data_dir / "thumbs"
        self.uploads = self.data_dir / "uploads"
        for d in (self.outputs, self.thumbs, self.uploads):
            d.mkdir(parents=True, exist_ok=True)
        self.index = self.data_dir / "jobs.json"

        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._load()
        self._worker = threading.Thread(target=self._loop, name="flowcut-worker", daemon=True)
        if autostart:
            self._worker.start()

    # ---- public API ------------------------------------------------------
    def submit(self, video: Path | str, options: dict, name: str | None = None) -> Job:
        video = Path(video).resolve()
        job_id = uuid.uuid4().hex[:12]
        job = Job(
            id=job_id,
            name=name or video.name,
            source=str(video),
            options=dict(options),
            output=str(self.outputs / f"{job_id}.mp4"),
        )
        with self._lock:
            self._jobs[job_id] = job
        self.log(job, f"queued {job.name} -> target {options.get('target', 45)}s, "
                      f"{options.get('format', 'horizontal')}, director {options.get('provider', 'auto')}")
        self._save()
        self._queue.put(job_id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def active(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status not in TERMINAL)

    def request_cancel(self, job: Job) -> bool:
        """Ask a job to stop. Analysis loops notice at their next progress tick."""
        if job.status in TERMINAL:
            return False
        job.cancel_requested = True
        if job.status == "queued":
            job.status, job.stage, job.pct = "cancelled", "cancelled", 0
            job.finished = time.time()
            self.log(job, "cancelled before it started")
        else:
            job.stage = "cancelling"
            self.log(job, "cancel requested - stopping after the current step")
        self._save()
        return True

    # ---- worker ----------------------------------------------------------
    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL:
                continue
            job.status, job.stage, job.pct = "running", "starting", 1
            self._save()
            try:
                if job.cancel_requested:
                    raise Cancelled("cancelled before it started")
                _execute(job, self)
                job.status, job.stage, job.pct = "done", "done", 100
            except Cancelled:
                job.status, job.stage, job.pct = "cancelled", "cancelled", 0
                job.summary, job.cuts, job.thumb = None, [], None
                self.log(job, "cancelled by user")
                if job.output:
                    Path(job.output).unlink(missing_ok=True)
                self._save()
            except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                self.log(job, "FAILED " + job.error)
                self.log(job, traceback.format_exc().splitlines()[-1])
            job.finished = time.time()
            self._save()

    def update(self, job: Job, **fields) -> None:
        for key, value in fields.items():
            setattr(job, key, value)

    def log(self, job: Job, line: str) -> None:
        for part in str(line).replace("\r", "\n").splitlines():
            part = part.strip()
            if not part:
                continue
            if job.logs and job.logs[-1] == part:
                continue
            job.logs.append(part)
        if len(job.logs) > 400:
            del job.logs[:-400]

    # ---- persistence -----------------------------------------------------
    def _save(self) -> None:
        try:
            payload = [j.public() for j in self.list()]
            self.index.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        except Exception:
            pass

    def _load(self) -> None:
        if not self.index.exists():
            return
        try:
            for row in json.loads(self.index.read_text(encoding="utf-8")):
                status = row.get("status", "error")
                error = row.get("error")
                finished = row.get("finished")
                if status not in TERMINAL:
                    # the server stopped while this job was queued or running:
                    # say so instead of showing an "error" with no explanation
                    error = (f"interrupted: the server stopped while this job was "
                             f"{row.get('status')} - run it again")
                    status = "error"
                    finished = finished or time.time()
                elif status == "error" and not error:
                    # a real failure always records its exception, so a failed row with
                    # no message is one a restart killed before the fix above existed
                    error = "interrupted: the server stopped before this job finished - run it again"
                    finished = finished or time.time()
                job = Job(
                    id=row["id"], name=row.get("source_name", "video"),
                    source=row.get("source", ""), options=row.get("options", {}),
                    output=row.get("output"), thumb=row.get("thumb"),
                    status=status, stage=row.get("stage", "done"),
                    pct=row.get("pct", 0), created=row.get("created", time.time()),
                    finished=finished, error=error,
                    cuts=row.get("cuts", []), summary=row.get("summary"),
                )
                self._jobs[job.id] = job
        except Exception:
            pass


def _execute(job: Job, manager: JobManager) -> None:
    """Run the pipeline, streaming its output into the job log."""
    settings = settings_for(job.options)
    out = Path(job.output)

    def on_stage(stage: str, pct: int) -> None:
        manager.update(job, stage=stage, pct=pct)

    # stages report progress from their inner loops, which is also where a cancel lands
    settings.on_progress = on_stage
    settings.on_tick = lambda: job.cancel_requested

    class _Sink(io.TextIOBase):
        def write(self, text: str) -> int:  # noqa: D401 - file-like
            manager.log(job, text)
            return len(text)

    with contextlib.redirect_stdout(_Sink()):
        summary = pipeline.run(job.source, settings, out=out, on_stage=on_stage)

    job.summary = summary
    cuts_file = work_dir(Path(job.source)) / "cuts.json"
    if cuts_file.exists():
        data = json.loads(cuts_file.read_text(encoding="utf-8"))
        job.cuts = data.get("cuts", [])
        manager.log(job, f"director: {data.get('provider')} -> {len(job.cuts)} cuts")

    thumb = manager.thumbs / f"{job.id}.jpg"
    try:
        ff_run([ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", "1", "-i", str(out), "-frames:v", "1", "-vf", "scale=-2:360",
                "-q:v", "4", str(thumb)])
        job.thumb = str(thumb)
    except Exception:
        job.thumb = None
