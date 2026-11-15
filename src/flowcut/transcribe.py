"""Whisper transcript with word timestamps and sentence units.

Sentences are the unit the LLM is allowed to select, so cuts can never land
mid-sentence: the model picks sentence ids, we own the timestamps.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import cache
from .config import Cancelled

# quieter, faster first runs on machines without developer-mode symlinks
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

END_PUNCT = re.compile(r"[.!?\u2026]['\"\u201d\u2019)]?$")


def _clean(word: str) -> str:
    return word.strip()


def build_sentences(words: list[dict], *, max_sentence: float = 14.0,
                    gap_split: float = 0.9, soft_gap: float = 1.4) -> list[dict]:
    """Group words into sentences using punctuation, pauses and a length cap.

    A split is *soft* when no full stop caused it and the pause was short: the
    speaker merely took a breath, so the next unit continues the same thought and
    the director is not allowed to start a cut there. A long silence is a real
    thought break and stays hard.
    """
    sentences: list[dict] = []
    current: list[dict] = []
    start_idx = 0
    pending_soft = False  # the previous unit was cut on a pause, not on punctuation
    for i, w in enumerate(words):
        if not current:
            start_idx = i
        current.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        span = w["end"] - current[0]["start"]
        gap = (nxt["start"] - w["end"]) if nxt else 99.0
        ends = END_PUNCT.search(_clean(w["word"])) is not None
        if ends or nxt is None or gap >= gap_split or span >= max_sentence:
            text = " ".join(_clean(x["word"]) for x in current)
            text = re.sub(r"\s+([,.!?;:])", r"\1", text).strip()
            if text:
                # a short pre-roll is nice, but it may not land inside the tail of the
                # previous word: whisper reports "and 70.58-71.42" and "you 71.42",
                # so a flat -0.05 would open the cut half way through "and"
                prev_word_end = words[start_idx - 1]["end"] if start_idx > 0 else 0.0
                sentences.append(
                    {
                        "start": round(max(0.0, max(prev_word_end, current[0]["start"] - 0.05)), 3),
                        "end": current[-1]["end"],
                        "text": text,
                        "first_word": start_idx,
                        "n_words": len(current),
                        # no full stop here: the next sentence continues this thought,
                        # so a cut may not simply begin there
                        "soft_start": pending_soft,
                    }
                )
            pending_soft = (not ends) and nxt is not None and gap < soft_gap
            current = []
    # give every sentence a trailing breath of silence, without eating the next one
    raw_ends = [s["end"] for s in sentences]
    for i, s in enumerate(sentences):
        nxt = sentences[i + 1] if i + 1 < len(sentences) else None
        room = (nxt["start"] - s["end"]) if nxt else 0.6
        s["end"] = round(s["end"] + min(0.30, max(0.0, room) * 0.45), 3)
        s["start"] = round(s["start"], 3)
    # Spans must not overlap, but a cut starts at sentence.start: pushing a start
    # later would clip the first word of that sentence. Resolve a touch by pulling
    # the *previous* end back instead, never by moving a start forward.
    for i in range(1, len(sentences)):
        prev, cur = sentences[i - 1], sentences[i]
        if cur["start"] < prev["end"] + 0.02:
            # never pull the end back inside the sentence's own last word: that word
            # is what the viewer hears getting chopped. Word times may overlap, so
            # the two sentences can share a few milliseconds of real audio.
            prev["end"] = round(max(prev["start"] + 0.10, raw_ends[i - 1]), 3)
        if cur["end"] <= cur["start"]:
            cur["end"] = round(cur["start"] + 0.3, 3)
    return sentences


def resolve_model(name: str) -> str:
    """Local snapshot for a CTranslate2 model name.

    faster-whisper 1.2.1 passes a kwarg that huggingface_hub 2.x dropped, so a bare
    model name breaks on a fresh install. Resolving the snapshot ourselves keeps
    downloads working and makes later runs load from disk.
    """
    if Path(name).exists():
        return str(Path(name))
    try:
        from faster_whisper.utils import _MODELS
        from huggingface_hub import snapshot_download

        repo = _MODELS.get(name)
        if repo:
            return snapshot_download(repo_id=repo)
    except Exception as exc:
        print(f"[transcript] snapshot resolve failed ({type(exc).__name__}: {exc})")
    return name


def load_pcm(wav: Path) -> "object":
    """Float32 mono 16 kHz samples.

    faster-whisper decodes the file through PyAV, and PyAV 19 removed the
    `metadata_errors` kwarg it passes; handing it samples skips that path and is
    faster anyway because ffmpeg already produced a 16 kHz wav.
    """
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa

        data = librosa.resample(np.asarray(data, dtype=np.float32), orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(data, dtype=np.float32)


def _transcribe_with(model_name: str, device: str, compute_type: str, wav: Path,
                     max_seconds: float | None, on_progress=None
                     ) -> tuple[list[dict], list[dict], str]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    audio = load_pcm(wav)
    if max_seconds:
        audio = audio[: int(max_seconds * 16000)]
    segments, info = model.transcribe(
        audio,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
        beam_size=5,
    )
    total = max(1e-6, len(audio) / 16000.0)
    words: list[dict] = []
    segs: list[dict] = []
    for seg in segments:
        if max_seconds and seg.start > max_seconds:
            break
        if on_progress is not None:
            on_progress(min(1.0, max(0.0, float(seg.end)) / total))
        words_in_seg = []
        for w in seg.words or []:
            wt = _clean(w.word)
            if not wt:
                continue
            entry = {"word": wt, "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
            words.append(entry)
            words_in_seg.append(entry)
        if words_in_seg:
            segs.append(
                {
                    "start": words_in_seg[0]["start"],
                    "end": words_in_seg[-1]["end"],
                    "text": seg.text.strip(),
                }
            )
    return words, segs, getattr(info, "language", "en") or "en"


def transcribe(wav: str | Path, out_json: str | Path, settings) -> dict:
    wav = Path(wav)
    out_json = Path(out_json)
    # "sentences": 2 - the soft-start flag changed the persisted schema, so older
    # transcripts must not be reused (audio/face caches are unaffected)
    signature = {"stage": "transcript", "model": settings.whisper_model,
                 "max_seconds": settings.max_seconds, "sentences": 4}
    if cache.fresh(out_json, **signature) and not settings.should_rerun("transcript"):
        return json.loads(out_json.read_text(encoding="utf-8"))

    attempts: list[tuple[str, str]] = []
    device = settings.whisper_device
    compute = settings.whisper_compute
    if device == "auto":
        try:
            import torch

            on_gpu = torch.cuda.is_available()
        except Exception:
            on_gpu = False
        attempts = [("cuda", "float16"), ("cpu", "int8")] if on_gpu else [("cpu", "int8")]
    else:
        attempts = [(device, compute if compute != "auto" else ("float16" if device == "cuda" else "int8"))]

    def _progress(frac: float) -> None:
        settings.report("transcribing speech", 8 + 32 * frac)

    local_model = resolve_model(settings.whisper_model)
    words: list[dict] = []
    segs: list[dict] = []
    language = "en"
    last_err: Exception | None = None
    for dev, comp in attempts:
        try:
            print(f"[transcript] faster-whisper {settings.whisper_model} on {dev}/{comp} ...")
            words, segs, language = _transcribe_with(
                local_model, dev, comp, wav, settings.max_seconds, on_progress=_progress
            )
            break
        except Cancelled:
            raise
        except Exception as exc:  # missing CUDA libs on Windows is the usual cause
            last_err = exc
            print(f"[transcript] {dev}/{comp} failed ({type(exc).__name__}: {str(exc)[:160]})")
    if not words:
        raise RuntimeError(f"transcription produced no words: {last_err}")

    sentences = build_sentences(words)
    for i, s in enumerate(sentences):
        s["id"] = i

    data = {
        **cache.meta(**signature),
        "language": language,
        "model": settings.whisper_model,
        "words": words,
        "segments": segs,
        "sentences": sentences,
        "duration": words[-1]["end"] if words else 0.0,
    }
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[transcript] {len(words)} words, {len(sentences)} sentences")
    return data
