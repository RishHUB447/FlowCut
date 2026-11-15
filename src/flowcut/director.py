"""The LLM director layer.

Feeds a professional-editor system prompt, the sentence-indexed transcript,
per-second audio/face signals and the fused hot windows to a free LLM, and asks
for a JSON cut list that references *sentence ids* only.

Providers (first key found wins, all free tiers):
  * Gemini   - GEMINI_API_KEY      (aistudio.google.com, no card)
  * Groq     - GROQ_API_KEY        (console.groq.com, no card)
  * any OpenAI-compatible base - OPENAI_API_KEY + OPENAI_BASE_URL (Ollama, OpenRouter)
  * offline  - deterministic editor heuristic, no key at all
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

from .config import MOODS
from .timeline import FRAGMENT_STARTS

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
# overridable so the keyed path can be exercised against a local stub in tests
def _gemini_base() -> str:
    return os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com")
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
OPENAI_MODELS = ["gpt-4o-mini"]
# keyless fallback: free anonymous tier, 1 request / 45 s / IP, gpt-oss-20b
POLLINATIONS_BASE = "https://text.pollinations.ai/openai"
POLLINATIONS_MODELS = ["openai-fast"]

_PROMPT = """You are "The Cutter": a professional short-form video editor who cuts trailers and YouTube Shorts for podcasts, gaming channels and streams. You have cut thousands of them, you know exactly why a viewer keeps scrolling and exactly why they stop.

You receive machine analysis of ONE long video: a sentence-indexed transcript with real timestamps, per-second audio events (laughter, gasps, screams, cheering, music, speech), per-second facial reactions (surprise, fear, happiness), a fused excitement curve, and the video's hot candidate windows.

Design a {duration_lo}-{duration_hi} second {framing} Short that makes a stranger stop in the first 2 seconds and then want the full video.

EDITORIAL RULES
1. WHOLE THOUGHTS ONLY. A cut starts at the beginning of a sentence and ends after the sentence that pays it off. Never start on a conjunction ("and", "so", "but", "because") or a bare pronoun whose antecedent is missing - include the setup sentence instead.
2. THE HOOK IS A BEAT, NOT A SUMMARY. The first cut must be the single most arresting moment: a scream, a "wait WHAT", a laugh-scream, a face of pure shock, an outrageous claim. It may come from minute 50. If the hook is out of order, that is correct; the story then continues chronologically.
3. CONTENT OVER SCORE. A high excitement score with nothing being said is worth one short reaction beat, not a clip. Never pick two cuts that make the same point.
4. REACTIONS ARE PUNCTUATION. When the audio is a gasp, a laugh or silence and the face reacts, that is a legal 2-4 second beat and a great pattern interrupt. Use at most two.
5. TENSION THEN RELEASE. Order the body so a claim is followed by its payoff, and hold the strongest payoff for the end.
6. SELF-CONTAINED. Prefer lines that a viewer with zero context understands. Drop inside jokes that need 20 minutes of setup, and never start an argument in the middle.
7. MOOD PER CUT for the music bed, exactly one of: tense, suspense, hype, funny, chill, motivational, horror.
8. BUDGET: {cuts_lo}-{cuts_hi} cuts, each {min_cut}-{max_cut} seconds, total {duration_lo}-{duration_hi} seconds, no overlapping or repeated sentences.

OUTPUT: JSON only, no prose, no markdown fences:
{{"cuts":[{{"start_sentence":12,"end_sentence":14,"role":"hook","mood":"funny","why":"one line: what the viewer gets"}}]}}
role is one of hook (exactly one), build, payoff. start_sentence and end_sentence are ids from the numbered transcript. Do not invent ids, do not output timestamps."""


def system_prompt(target: float = 45.0, max_cuts: int = 8, min_cut: float = 3.0,
                  max_cut: float = 12.0, vertical: bool = True) -> str:
    """The same editor brief, with the budget the user actually asked for."""
    duration_lo = max(10, int(target * 0.75))
    duration_hi = max(duration_lo + 5, int(target * 1.25))
    return _PROMPT.format(
        duration_lo=duration_lo,
        duration_hi=duration_hi,
        framing="vertical" if vertical else "horizontal",
        cuts_lo=min(4, max_cuts),
        cuts_hi=max_cuts,
        min_cut=f"{min_cut:.0f}",
        max_cut=f"{max_cut:.0f}",
    )


SYSTEM_PROMPT = system_prompt()


# --------------------------------------------------------------------------
# brief
# --------------------------------------------------------------------------
def _fmt(t: float) -> str:
    t = max(0, int(round(t)))
    return f"{t // 60:02d}:{t % 60:02d}"


def _signal_tokens(sig: dict) -> str:
    parts = []
    if sig.get("laughter", 0) > 0.18:
        parts.append(f"laugh={sig['laughter']:.2f}")
    if sig.get("gasp", 0) > 0.2:
        parts.append(f"gasp={sig['gasp']:.2f}")
    if sig.get("reaction", 0) > 0.5:
        parts.append(f"face={sig['reaction']:.2f}")
    if sig.get("speech", 1) < 0.15:
        parts.append("no-speech")
    parts.append(f"exc={sig.get('excitement', 0):.2f}")
    if sig.get("mood_hint"):
        parts.append(f"hint={sig['mood_hint']}")
    return " ".join(parts)


def _sentence_signals(sentences: list[dict], per_second: list[dict]) -> list[dict]:
    out = []
    for s in sentences:
        lo, hi = int(s["start"]), max(int(s["start"]) + 1, int(s["end"]) + 1)
        rows = per_second[lo:hi] or []
        if not rows:
            out.append({})
            continue
        out.append({
            "excitement": max(r["excitement"] for r in rows),
            "laughter": max(r["laughter"] for r in rows),
            "gasp": max(r["gasp"] for r in rows),
            "reaction": max(r["reaction"] for r in rows),
            "speech": sum(r["speech"] for r in rows) / len(rows),
            "mood_hint": max(rows, key=lambda r: r["excitement"]).get("mood_hint", "chill"),
        })
    return out


def build_brief(video_info: dict, transcript: dict, signals: dict, settings) -> tuple[str, str, dict]:
    sentences = transcript["sentences"]
    per_second = signals["per_second"]
    sig = _sentence_signals(sentences, per_second)
    summary = signals.get("summary", {})

    header = (
        f"VIDEO: {Path(video_info.get('path', 'video')).name}\n"
        f"- length {_fmt(video_info.get('duration', 0))} ({video_info.get('duration', 0):.0f}s), "
        f"{video_info.get('width', 0)}x{video_info.get('height', 0)}\n"
        f"- {len(sentences)} sentences, talking in {summary.get('talking_pct', 0)}% of seconds, "
        f"face on screen {summary.get('face_pct', 0)}% of seconds\n"
        f"- peak excitement {summary.get('peak_excitement', 0):.2f}\n\n"
        "SIGNAL LEGEND: laugh/gasp = AudioSet event probability, face = surprise|fear on the speaker's face, "
        "exc = fused excitement, no-speech = silence or reaction only, hint = mood guess.\n"
        "Sentence lines: [id] MM:SS-MM:SS (signals) \"what was said\"\n"
    )

    # candidate windows with their local transcript
    lines = ["\nCANDIDATE WINDOWS (chronological; a hot zone, not a required cut)"]
    used: set[int] = set()
    for w in signals.get("windows", []):
        window_rows = per_second[int(w["start"]):int(w["end"]) + 1] or [{}]
        loud = max(window_rows, key=lambda r: r.get("excitement", 0))
        lines.append(
            f"\n--- window {_fmt(w['start'])}-{_fmt(w['end'])} "
            f"peak_exc={w.get('score', 0):.2f} {_signal_tokens(loud)}"
        )
        # a little context on either side makes the payoff obvious, but a 2 hour
        # podcast must not blow the token budget: keep the lines nearest the peak
        lo = int(w["start"]) - 6
        hi = int(w["end"]) + 6
        block = [s for s in sentences if s["end"] >= lo and s["start"] <= hi]
        if len(block) > 12:
            block.sort(key=lambda s: abs((s["start"] + s["end"]) / 2 - w["peak"]))
            block = sorted(block[:12], key=lambda s: s["id"])
        for s in block:
            if s["id"] in used:
                continue
            used.add(s["id"])
            text = s["text"] if len(s["text"]) <= 220 else s["text"][:217] + "..."
            lines.append(f"  [{s['id']}] {_fmt(s['start'])}-{_fmt(s['end'])} "
                         f"({_signal_tokens(sig[s['id']])}) \"{text}\"")

    # whole-video outline so the model knows the story, not just the spikes
    lines.append("\nGLOBAL OUTLINE (whole video, evenly sampled - context only)")
    step = max(1, len(sentences) // 32)
    for s in sentences[::step][:36]:
        text = s["text"] if len(s["text"]) <= 150 else s["text"][:147] + "..."
        lines.append(f"  [{s['id']}] {_fmt(s['start'])} \"{text}\"")

    lines.append(
        f"\nCONSTRAINTS\n- total {int(settings.target_seconds * 0.75)}-{int(settings.target_seconds * 1.25)}s\n"
        f"- {min(4, settings.max_cuts)}-{settings.max_cuts} cuts, each "
        f"{settings.min_cut:.0f}-{settings.max_cut:.0f}s\n"
        f"- moods: {', '.join(MOODS)}\n"
        "- exactly one cut with role=hook, placed first\n"
        "- return the JSON object only"
    )
    system = system_prompt(settings.target_seconds, settings.max_cuts,
                           settings.min_cut, settings.max_cut, settings.vertical)
    return system, header + "\n".join(lines), {"sentences_in_brief": len(used)}


# --------------------------------------------------------------------------
# providers
# --------------------------------------------------------------------------
class LLMError(RuntimeError):
    pass


def detect_provider(settings) -> str:
    p = (settings.llm_provider or "auto").lower()
    if p != "auto":
        return p
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL"):
        return "openai"
    return "pollinations"


def _post(url: str, *, headers: dict, payload: dict, timeout: int = 180) -> dict:
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == 2:
                raise LLMError(f"network error: {exc}") from exc
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 402 and attempt < 2:
            # free tier:
            # "Free limit reached: 1 reply every 45 seconds per IP. Retry after 22s"
            hint = re.search(r"[Rr]etry after (\d+)\s*s", r.text or "")
            wait = int(hint.group(1)) + 3 if hint else 50
            print(f"[director] free-tier limit hit, waiting {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            wait = 5 * (attempt + 1)
            print(f"[director] HTTP {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
    raise LLMError("unreachable")


def _call_gemini(system: str, user: str, settings) -> tuple[str, str]:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    models = [settings.llm_model] if settings.llm_model else GEMINI_MODELS
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0.35,
            "responseMimeType": "application/json",
            "maxOutputTokens": 8192,
        },
    }
    last = "no model tried"
    for model in models:
        url = f"{_gemini_base().rstrip('/')}/v1beta/models/{model}:generateContent"
        try:
            data = _post(url, headers={"x-goog-api-key": key}, payload=payload)
        except LLMError as exc:
            last = str(exc)
            print(f"[director] {model}: {last[:200]}")
            if "429" in last or "404" in last or "400" in last:
                continue
            raise
        text = ""
        for part in data.get("candidates", [{}])[0].get("content", {}).get("parts", []):
            text += part.get("text", "")
        if text.strip():
            return text, f"gemini:{model}"
        last = f"empty response from {model}"
    raise LLMError(last)


def _call_openai_compatible(system: str, user: str, settings, *, base: str,
                            key: str | None, models: list[str], label: str,
                            json_mode: bool = True, max_tokens: int | None = None,
                            token_key: str = "max_tokens",
                            reasoning_effort: str | None = None) -> tuple[str, str]:
    payload = {
        "model": models[0],
        "temperature": 0.35,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if max_tokens:
        payload[token_key] = max_tokens
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    last = "no model tried"
    for model in models:
        payload["model"] = model
        try:
            data = _post(base.rstrip("/") + "/chat/completions", headers=headers, payload=payload)
        except LLMError as exc:
            last = str(exc)
            print(f"[director] {label}/{model}: {last[:200]}")
            if any(code in last for code in ("404", "400", "429")):
                continue
            raise
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        if text and text.strip():
            return text, f"{label}:{model}"
        last = f"empty response from {model}"
    raise LLMError(last)


def _call_groq(system: str, user: str, settings) -> tuple[str, str]:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is not set")
    models = [settings.llm_model] if settings.llm_model else GROQ_MODELS
    return _call_openai_compatible(
        system, user, settings,
        base=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        key=key, models=models, label="groq",
    )


def _call_openai(system: str, user: str, settings) -> tuple[str, str]:
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    key = os.getenv("OPENAI_API_KEY")
    models = [settings.llm_model] if settings.llm_model else OPENAI_MODELS
    return _call_openai_compatible(system, user, settings, base=base, key=key,
                                   models=models, label="openai")


def _call_pollinations(system: str, user: str, settings) -> tuple[str, str]:
    """Keyless fallback. No JSON mode and a hard 1-req/45s limit on the free tier.

    It is a reasoning model, so it needs a big output budget or it burns the whole
    allowance thinking and returns nothing.
    """
    models = [settings.llm_model] if settings.llm_model else POLLINATIONS_MODELS
    return _call_openai_compatible(system, user, settings, base=POLLINATIONS_BASE, key=None,
                                   models=models, label="pollinations", json_mode=False,
                                   max_tokens=4096, token_key="max_completion_tokens",
                                   reasoning_effort="low")


def call_llm(system: str, user: str, settings) -> tuple[str, str]:
    provider = detect_provider(settings)
    if provider == "gemini":
        return _call_gemini(system, user, settings)
    if provider == "groq":
        return _call_groq(system, user, settings)
    if provider in ("pollinations", "free", "keyless"):
        return _call_pollinations(system, user, settings)
    if provider in ("openai", "ollama", "openrouter"):
        if provider == "ollama":
            os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:11434/v1")
        elif provider == "openrouter":
            os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
            os.environ.setdefault("OPENAI_API_KEY", os.getenv("OPENROUTER_API_KEY", ""))
        return _call_openai(system, user, settings)
    raise LLMError("no provider")


# --------------------------------------------------------------------------
# parsing / validation
# --------------------------------------------------------------------------
def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        chunk = text[start:end + 1]
        chunk = re.sub(r",\s*([}\]])", r"\1", chunk)  # trailing commas
        return json.loads(chunk)
    raise LLMError(f"model did not return JSON: {text[:300]}")


def validate(payload: dict, sentences: list[dict]) -> list[dict]:
    cuts = payload.get("cuts") if isinstance(payload, dict) else payload
    if not isinstance(cuts, list):
        raise LLMError("payload has no 'cuts' list")
    n = len(sentences)
    clean = []
    for c in cuts:
        if not isinstance(c, dict):
            continue
        s, e = c.get("start_sentence"), c.get("end_sentence")
        if s is None or e is None:
            continue
        try:
            s, e = int(s), int(e)
        except (TypeError, ValueError):
            continue
        if not (0 <= s < n and 0 <= e < n):
            continue
        if e < s:
            s, e = e, s
        clean.append({
            "start_sentence": s,
            "end_sentence": e,
            "role": c.get("role", "build"),
            "mood": c.get("mood", "chill"),
            "why": c.get("why", ""),
            "score": float(c.get("score") or 0.0),
        })
    if not clean:
        raise LLMError("no usable cuts after validation")
    return clean


# --------------------------------------------------------------------------
# offline editor: same rules, no key
# --------------------------------------------------------------------------
def heuristic_cuts(transcript: dict, signals: dict, settings) -> list[dict]:
    """No-key fallback: same editorial rules, expressed as penalties."""
    sentences = transcript["sentences"]
    per_second = signals["per_second"]
    sig = _sentence_signals(sentences, per_second)

    def score(i: int) -> float:
        s = sentences[i]
        base = sig[i].get("excitement", 0) if sig[i] else 0.0
        words = s["n_words"]
        dur = s["end"] - s["start"]
        shape = 1.0 if 6 <= words <= 45 and 2.5 <= dur <= 12.0 else 0.45
        reaction = 0.25 * sig[i].get("reaction", 0) if sig[i] else 0
        value = (base + reaction) * shape
        # a sentence that opens on "because" reads as a fragment to a cold viewer
        first = re.sub(r"[^a-z]", "", s["text"].split()[0].lower()) if s["text"].split() else ""
        if first in FRAGMENT_STARTS:
            value *= 0.55
        if words < 5:
            value *= 0.5
        return value

    ranked = sorted(range(len(sentences)), key=score, reverse=True)
    picks: list[dict] = []
    taken: set[int] = set()
    for i in ranked:
        if len(picks) >= settings.max_cuts:
            break
        if sentences[i]["n_words"] < 4:
            continue
        if any(j in taken for j in range(i - 2, i + 3)):
            continue
        taken.add(i)
        mood = sig[i].get("mood_hint", "chill") if sig[i] else "chill"
        picks.append({
            "start_sentence": i, "end_sentence": i, "role": "build",
            "mood": mood, "score": round(score(i), 3),
            "why": f"heuristic: excitement {score(i):.2f}, {sentences[i]['n_words']} words",
        })
    if picks:
        picks[0]["role"] = "hook"
    return picks


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def direct(video_info: dict, transcript: dict, signals: dict, settings, out_json: Path,
           cache_dir: Path) -> dict:
    provider = detect_provider(settings)
    system, user, meta = build_brief(video_info, transcript, signals, settings)
    (cache_dir / "brief.txt").parent.mkdir(parents=True, exist_ok=True)
    (cache_dir / "brief.txt").write_text(f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}",
                                         encoding="utf-8")

    raw: list[dict] = []
    used_provider = "offline"
    error = None
    cache_file = None
    if provider != "offline":
        digest = hashlib.sha256((provider + system + user).encode()).hexdigest()[:16]
        cache_file = cache_dir / f"{digest}.json"
        if cache_file.exists() and not settings.should_rerun("director"):
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            print(f"[director] cached response from {cached['provider']}")
            raw = cached["cuts"]
            used_provider = cached["provider"]
        else:
            try:
                print(f"[director] asking {provider} ...")
                t0 = time.time()
                text, used_provider = call_llm(system, user, settings)
                payload = parse_json(text)
                raw = validate(payload, transcript["sentences"])
                print(f"[director] {used_provider} returned {len(raw)} cuts in {time.time() - t0:.1f}s")
                cache_file.write_text(json.dumps({"provider": used_provider, "cuts": raw,
                                                  "raw_text": text}, indent=1), encoding="utf-8")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"[director] LLM failed ({error[:300]}) - using offline editor heuristic")
                raw = []
    if not raw:
        used_provider = "offline"
        raw = heuristic_cuts(transcript, signals, settings)
        print(f"[director] offline heuristic picked {len(raw)} cuts")

    data = {
        "provider": used_provider,
        "llm_error": error,
        "brief_meta": meta,
        "raw_cuts": raw,
    }
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data
