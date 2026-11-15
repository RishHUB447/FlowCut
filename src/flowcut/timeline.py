"""Timeline: the LLM never owns a timestamp.

The director picks *sentence ids*. This module turns those ids into real start/end
times on the source video, expands short cuts so they read as complete thoughts,
kills overlaps, enforces the duration budget and orders the cuts (hook first,
story chronological).

Two editorial rules are enforced here rather than merely requested from the model:
  * a cut may not start on a dangling conjunction or a bare pronoun - it walks
    back over the setup sentence instead;
  * a cut may not grow into its neighbour when it is padded to the minimum length.
"""
from __future__ import annotations

import re

from .config import MOODS

# openers that read as a fragment to a viewer who has just joined
FRAGMENT_STARTS = {"and", "but", "so", "because", "or", "then", "it", "that", "this",
                   "which", "also", "if", "as", "while", "when", "cause", "they", "he",
                   "she", "those", "these"}


def sentence_span(sentences: list[dict], sid: int) -> tuple[float, float]:
    s = sentences[sid]
    return float(s["start"]), float(s["end"])


def span_of(sentences: list[dict], start_id: int, end_id: int) -> tuple[float, float]:
    return float(sentences[start_id]["start"]), float(sentences[end_id]["end"])


def snap_time(sentences: list[dict], t: float) -> int:
    """Sentence whose time span contains t (nearest otherwise)."""
    for s in sentences:
        if s["start"] <= t <= s["end"]:
            return int(s["id"])
    return min(range(len(sentences)), key=lambda i: abs(sentences[i]["start"] - t))


def _normalise_mood(mood: str | None, fallback: str = "chill") -> str:
    if not mood:
        return fallback if fallback in MOODS else "chill"
    m = str(mood).lower().strip()
    m = re.sub(r"[^a-z]", "", m)
    aliases = {
        "funny": "funny", "comedy": "funny", "laugh": "funny", "humor": "funny", "humour": "funny",
        "hype": "hype", "hypebeast": "hype", "exciting": "hype", "energetic": "hype",
        "intense": "hype", "shock": "hype", "crazy": "hype",
        "tense": "tense", "tension": "tense", "dramatic": "tense", "serious": "tense",
        "suspense": "suspense", "suspenseful": "suspense", "scary": "suspense",
        "chill": "chill", "calm": "chill", "reflective": "chill", "emotional": "chill",
        "motivational": "motivational", "inspiring": "motivational", "hype_motivational": "motivational",
        "horror": "horror", "creepy": "horror", "dark": "horror",
    }
    if m in aliases:
        return aliases[m]
    for key, val in aliases.items():
        if key in m:
            return val
    return fallback if fallback in MOODS else "chill"


def starts_fragment(sentence: dict) -> bool:
    text = (sentence.get("text") or "").strip()
    if not text:
        return False
    first = re.sub(r"[^a-z']", "", text.split()[0].lower())
    return first in FRAGMENT_STARTS


def _expand_fragment_start(c: dict, sentences: list[dict], max_back: int = 3) -> None:
    """Pull the start back over a dangling opener ("and then he said...").

    A sentence that only exists because the speaker paused is also mid-thought, so
    the cut takes the sentence that set it up instead of starting on the tail.
    """
    for _ in range(max_back):
        if c["start_id"] <= 0:
            return
        first = sentences[c["start_id"]]
        if not (starts_fragment(first) or first.get("soft_start")):
            return
        c["start_id"] -= 1


def resolve(raw_cuts: list[dict], sentences: list[dict], settings) -> list[dict]:
    """Raw LLM/heuristic cuts -> exact, non-overlapping, budgeted cut list."""
    if not sentences:
        return []
    last_id = len(sentences) - 1
    candidates: list[dict] = []

    for raw in raw_cuts:
        start_id = raw.get("start_sentence")
        end_id = raw.get("end_sentence")
        try:
            if start_id is not None:
                start_id = int(start_id)
            if end_id is not None:
                end_id = int(end_id)
        except (TypeError, ValueError):
            start_id = end_id = None

        # fall back to timestamps if the model ignored the sentence-id contract
        if start_id is None and raw.get("start") is not None:
            start_id = snap_time(sentences, float(raw["start"]))
        if end_id is None and raw.get("end") is not None:
            end_id = snap_time(sentences, float(raw["end"]))
        if start_id is None:
            continue
        if end_id is None:
            end_id = start_id
        start_id = max(0, min(last_id, start_id))
        end_id = max(0, min(last_id, end_id))
        if end_id < start_id:
            start_id, end_id = end_id, start_id

        candidates.append({
            "start_id": start_id,
            "end_id": end_id,
            "mood": _normalise_mood(raw.get("mood"), _hint(raw)),
            "role": str(raw.get("role") or "").lower().strip() or "build",
            "why": str(raw.get("why") or "").strip()[:240],
            "score": float(raw.get("score") or 0.0),
        })

    if not candidates:
        return []

    # 0. never open on a dangling conjunction: walk back to the setup sentence
    for c in candidates:
        _expand_fragment_start(c, sentences)

    # 1. same sentences twice = wasted screen time
    seen: dict[tuple[int, int], dict] = {}
    for c in candidates:
        key = (c["start_id"], c["end_id"])
        if key not in seen or c["score"] > seen[key]["score"]:
            seen[key] = c
    candidates = list(seen.values())

    # 2. order: the strongest hook at the top, rest chronological
    candidates.sort(key=lambda c: (c["start_id"], c["end_id"]))
    hooks = [c for c in candidates if c["role"] == "hook"] or [max(candidates, key=lambda c: c["score"])]
    hook = max(hooks, key=lambda c: c["score"])
    hook["role"] = "hook"
    body = [c for c in candidates if c is not hook]
    body.sort(key=lambda c: c["start_id"])
    ordered = [hook] + body

    # 3. expand to whole sentences. No padding yet: a cut may only be padded once
    #    its neighbours are known, or it grows straight through them.
    for c in ordered:
        c["start"], c["end"] = span_of(sentences, c["start_id"], c["end_id"])
        c["duration"] = round(c["end"] - c["start"], 3)

    # 4. drop overlaps. The cut that starts earlier carries the setup, so it wins;
    #    only the hook outranks it.
    kept: list[dict] = []
    for c in ordered:
        clash = next((k for k in kept if c["start"] < k["end"] - 0.15 and c["end"] > k["start"] + 0.15), None)
        if clash:
            if c["role"] == "hook" and clash["role"] != "hook":
                kept.remove(clash)
            elif clash["role"] == "hook":
                continue
            elif c["start"] < clash["start"] - 0.01:
                kept.remove(clash)
            else:
                continue
        kept.append(c)

    _fit_all(kept, sentences, settings)
    kept = [c for c in kept if c["duration"] >= 1.0]
    kept.sort(key=lambda c: 0 if c["role"] == "hook" else 1)

    # 5. duration budget
    kept = _enforce_budget(kept, settings, sentences)

    # 6. final sort: hook, then story order
    hook_cuts = [c for c in kept if c["role"] == "hook"][:1]
    rest = sorted([c for c in kept if c not in hook_cuts], key=lambda c: c["start"])
    final = hook_cuts + rest

    out = []
    for i, c in enumerate(final):
        out.append({
            "index": i,
            "start": round(c["start"], 3),
            "end": round(c["end"], 3),
            "duration": round(c["end"] - c["start"], 3),
            "mood": c["mood"],
            "role": c["role"],
            "why": c["why"],
            "start_sentence": c["start_id"],
            "end_sentence": c["end_id"],
            "text": " ".join(sentences[j]["text"] for j in range(c["start_id"], c["end_id"] + 1)),
        })
    return out


def _hint(raw: dict) -> str:
    m = str(raw.get("mood") or raw.get("tone") or "").lower()
    return m if m in MOODS else "chill"


def _fit_duration(c: dict, sentences: list[dict], settings, *,
                  lo: float | None = None, hi: float | None = None) -> None:
    """Never cut mid-sentence, so grow/shrink by whole sentences only.

    `lo`/`hi` are the neighbouring cuts' boundaries: growth stops there, so padding
    a short cut can never eat the start of the next one.
    """
    last = len(sentences) - 1
    guard = 0
    while (c["end"] - c["start"]) < settings.min_cut and guard < 4:
        guard += 1
        grew = False
        nxt = c["end_id"] + 1
        if nxt <= last and (hi is None or sentences[nxt]["end"] <= hi + 0.02):
            c["end_id"], grew = nxt, True
        else:
            prev = c["start_id"] - 1
            if prev >= 0 and (lo is None or sentences[prev]["start"] >= lo - 0.02):
                c["start_id"], grew = prev, True
        if not grew:
            break
        c["start"], c["end"] = span_of(sentences, c["start_id"], c["end_id"])
    guard = 0
    while (c["end"] - c["start"]) > settings.max_cut and c["end_id"] > c["start_id"] and guard < 8:
        guard += 1
        c["end_id"] -= 1
        c["end"] = sentences[c["end_id"]]["end"]
    c["duration"] = round(c["end"] - c["start"], 3)


def _fit_all(kept: list[dict], sentences: list[dict], settings) -> None:
    """One bounded fitting pass, each cut limited by its chronological neighbours."""
    chrono = sorted(kept, key=lambda c: c["start"])
    for i, c in enumerate(chrono):
        lo = chrono[i - 1]["end"] if i > 0 else None
        hi = chrono[i + 1]["start"] if i + 1 < len(chrono) else None
        c["start"], c["end"] = span_of(sentences, c["start_id"], c["end_id"])
        _fit_duration(c, sentences, settings, lo=lo, hi=hi)


def _enforce_budget(cuts: list[dict], settings, sentences: list[dict]) -> list[dict]:
    """Hit the target length by whole sentences: drop, trim, then extend."""
    target = settings.target_seconds
    kept = list(cuts)[: settings.max_cuts]

    def total() -> float:
        return sum(c["duration"] for c in kept)

    while len(kept) > 3 and total() > target * 1.2:
        droppable = [c for c in kept if c["role"] != "hook"]
        if not droppable:
            break
        kept.remove(min(droppable, key=lambda c: c.get("score", 0)))

    guard = 0
    while total() > target * 1.2 and guard < 10:
        guard += 1
        trimmable = [c for c in kept if c["end_id"] > c["start_id"]]
        if not trimmable:
            break
        longest = max(trimmable, key=lambda c: c["duration"])
        longest["end_id"] -= 1
        longest["start"], longest["end"] = span_of(sentences, longest["start_id"], longest["end_id"])
        longest["duration"] = longest["end"] - longest["start"]

    guard = 0
    while total() < target * 0.8 and guard < 12:
        guard += 1
        options = []
        for c in kept:
            nxt = c["end_id"] + 1
            if nxt >= len(sentences):
                continue
            new_end = sentences[nxt]["end"]
            if new_end - c["start"] > settings.max_cut:
                continue
            if any(o is not c and o["start"] < new_end + 0.02 and o["end"] > sentences[nxt]["start"]
                   for o in kept):
                continue
            options.append(c)
        if not options:
            break
        cand = max(options, key=lambda c: c.get("score", 0))
        cand["end_id"] += 1
        cand["start"], cand["end"] = span_of(sentences, cand["start_id"], cand["end_id"])
        cand["duration"] = cand["end"] - cand["start"]

    # 4. a director list can also come in *under* the request. Extending the chosen
    #    cuts is not always possible (they may already be at max length or sit next
    #    to a neighbour), so pull in whole unused sentences instead of shipping a
    #    short that is 30 s when 45 s was asked for.
    guard = 0
    while total() < target * 0.8 and len(kept) < settings.max_cuts and guard < 6:
        guard += 1
        used = {i for c in kept for i in range(c["start_id"], c["end_id"] + 1)}
        best = None
        for sid in range(len(sentences)):
            if sid in used:
                continue
            start_t = float(sentences[sid]["start"])
            if any(o["start"] - 0.02 < start_t < o["end"] + 0.02 for o in kept):
                continue
            end = sid
            while end + 1 < len(sentences) and (end + 1) not in used:
                nxt_end = float(sentences[end + 1]["end"])
                if nxt_end - start_t > settings.max_cut:
                    break
                if any(o["start"] < nxt_end - 0.02 and o["end"] > start_t + 0.02 for o in kept):
                    break
                end += 1
            dur = round(float(sentences[end]["end"]) - start_t, 3)
            if dur < settings.min_cut or dur > settings.max_cut:
                continue
            # a beat that carries on from a kept cut keeps the story moving; a run
            # from the far end of the video is only a last resort
            gap = min(max(c["start"] - (start_t + dur), start_t - c["end"], 0.0)
                      for c in kept)
            key = (round(abs(gap), 2) > 12.0, -dur)
            if best is None or key < best["key"]:
                nearest = min(kept, key=lambda c: abs(c["start"] - start_t))
                best = {"start_id": sid, "end_id": end, "start": start_t,
                        "end": float(sentences[end]["end"]), "duration": dur,
                        "mood": nearest["mood"], "role": "build", "score": 0.0,
                        "key": key,
                        "why": "extra beat: the director's list was under the requested length"}
        if best is None or total() + best["duration"] > target * 1.2:
            break
        best.pop("key", None)
        kept.append(best)

    _fit_all(kept, sentences, settings)
    return kept
