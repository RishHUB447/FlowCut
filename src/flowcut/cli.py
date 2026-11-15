"""Command line: run the pipeline, evaluate the models, inspect a cut list."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_MUSIC, Settings, work_dir


def _settings_from_args(args) -> Settings:
    s = Settings()
    if getattr(args, "target", None):
        s.target_seconds = args.target
    if getattr(args, "max_cuts", None):
        s.max_cuts = args.max_cuts
    if getattr(args, "max_seconds", None):
        s.max_seconds = args.max_seconds
    if getattr(args, "whisper_model", None):
        s.whisper_model = args.whisper_model
    if getattr(args, "whisper_device", None):
        s.whisper_device = args.whisper_device
    if getattr(args, "provider", None):
        s.llm_provider = args.provider
    if getattr(args, "model", None):
        s.llm_model = args.model
    if getattr(args, "face_fps", None):
        s.face_fps = args.face_fps
    if getattr(args, "detector", None):
        s.face_detector = args.detector
    if getattr(args, "music", None):
        s.music_dir = Path(args.music)
    if getattr(args, "vertical", False):
        s.vertical = True
        s.vertical_mode = "pad"
    if getattr(args, "vertical_crop", False):
        s.vertical = True
        s.vertical_mode = "crop"
    if getattr(args, "no_audio_model", False):
        s.use_audio_model = False
    if getattr(args, "device", None):
        s.audio_device = args.device
    s.force = bool(getattr(args, "force", False))
    s.force_stages = set(getattr(args, "force_stage", None) or [])
    return s


def cmd_serve(args) -> int:
    from .api.app import serve

    print(f"FlowCut API + UI on http://{args.host}:{args.port}  (docs at /docs)")
    serve(host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_run(args) -> int:
    from .pipeline import run

    settings = _settings_from_args(args)
    summary = run(args.video, settings, out=args.out, skip_faces=args.no_faces,
                  plots=not args.no_plots)
    print(f"\nOutput: {summary['output']}")
    print(f"Duration: {summary['duration']}s from {summary['cuts']} cuts "
          f"via {summary['provider']}")
    return 0


def cmd_eval(args) -> int:
    from .evaluate import evaluate

    settings = _settings_from_args(args)
    report = evaluate(args.video, settings, minutes=args.minutes, sample_frames=args.sample_frames)
    print("\n=== EVALUATION ===")
    for section, rows in report.items():
        if isinstance(rows, dict):
            print(f"\n[{section}]")
            for k, v in rows.items():
                print(f"  {k:32s} {v}")
    return 0


def cmd_verify(args) -> int:
    from .verify import audit_workdir

    report = audit_workdir(args.video, work_root=args.work)
    print(f"\n=== VERIFY {args.video} ===")
    print(f"cuts          {report['cuts']}")
    print(f"total         {report['total_duration']}s  (range {report['duration_range']})")
    if "budget" in report:
        b = report["budget"]
        print(f"budget        {b['actual']}s of {b['target']}s "
              f"allowed {b['allowed'][0]}-{b['allowed'][1]}s -> {'ok' if b['ok'] else 'FAIL'}")
    print(f"overlaps      {len(report['overlaps'])}")
    if "render" in report:
        r = report["render"]
        print(f"render        {r['resolution']}  drift {r['drift']}s  music={r['music']}")
    if "hook" in report:
        h = report["hook"]
        print(f"hook          cut start {h['start']}s, chronological rank "
              f"{(h.get('chronological_rank') or 0) + 1}, excitement rank "
              f"{h.get('excitement_rank', '?')}")
    for row in report["cuts_rows"]:
        print(f"  #{row['index']} {row['start']:7.2f}-{row['end']:7.2f} "
              f"{row['words']:3d} words  \"{row['text'][:48]}\"")
    if report["ok"]:
        print("\nOK: every cut starts and ends on a clean sentence/word boundary"
              if not report["violations"] else "\nOK")
    else:
        print("\nVIOLATIONS")
        for v in report["violations"]:
            print(f"  - {v}")
    return 0 if report["ok"] else 1


def cmd_cuts(args) -> int:
    wd = work_dir(Path(args.video).resolve())
    path = wd / "cuts.json"
    if not path.exists():
        print(f"no cuts yet - run: python -m flowcut run \"{args.video}\"")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"{data['video']}  ({data['provider']}, {data['total']}s)")
    for c in data["cuts"]:
        print(f"  #{c['index']} {c['start']:7.2f}-{c['end']:7.2f} "
              f"[{c['mood']:12s}] {c['role']:6s} {c['why'][:60]}")
        print(f"      \"{c['text'][:140]}\"")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--target", type=float, help="target length in seconds (default 45)")
    common.add_argument("--max-cuts", type=int, help="max number of cuts (default 8)")
    common.add_argument("--max-seconds", type=float, help="only analyse the first N seconds")
    common.add_argument("--whisper-model", help="faster-whisper model (default distil-large-v3)")
    common.add_argument("--whisper-device", choices=["auto", "cpu", "cuda"])
    common.add_argument("--provider",
                        help="gemini | groq | openai | ollama | pollinations | offline")
    common.add_argument("--model", help="override the LLM model id")
    common.add_argument("--face-fps", type=float, help="face samples per second (default 2)")
    common.add_argument("--detector", choices=["yunet", "haar"])
    common.add_argument("--music", help=f"music folder (default {DEFAULT_MUSIC})")
    common.add_argument("--vertical", action="store_true",
                        help="render 1080x1920 with a blurred background")
    common.add_argument("--vertical-crop", action="store_true",
                        help="render 1080x1920 by cropping to fill (cuts the sides)")
    common.add_argument("--no-audio-model", action="store_true", help="librosa only, no AST")
    common.add_argument("--device", help="torch device for audio models (cpu/cuda)")
    common.add_argument("--force", action="store_true", help="ignore every cached stage")
    common.add_argument("--force-stage", action="append",
                        help="re-run one stage: transcript|audio|faces|director")

    p = argparse.ArgumentParser(prog="flowcut", description="Long video in, YouTube Short out.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", parents=[common], help="analyse a video and render the Short")
    r.add_argument("video")
    r.add_argument("--out", help="output mp4 path (default work/<video>/final.mp4)")
    r.add_argument("--no-faces", action="store_true", help="skip the face stage")
    r.add_argument("--no-plots", action="store_true")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", parents=[common], help="evaluate each model on a video")
    e.add_argument("video")
    e.add_argument("--minutes", type=float, default=3.0, help="minutes of video to evaluate")
    e.add_argument("--sample-frames", type=int, default=150)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("cuts", help="print the last cut list for a video")
    c.add_argument("video")
    c.set_defaults(func=cmd_cuts)

    v = sub.add_parser("verify", help="audit the cut list against transcript timings")
    v.add_argument("video")
    v.add_argument("--work", help="read this work dir instead of work/<slug>")
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser("serve", help="run the local API and demo UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
