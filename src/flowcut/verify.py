"""Audit a finished Short against the transcript it was cut from.

Everything here is measured, not eyeballed: a cut may not begin or end inside a
spoken word, it must sit on sentence boundaries, cuts may not overlap on the source
timeline, the total must match the requested budget, the render must come out in the
requested frame, and the hook must be the strongest flagged moment.
"""
from __future__ import annotations

import json
from pathlib import Path

EPS = 0.06  # a boundary this close to a word edge counts as clean
ALIGN_TOL = 0.08  # how far a cut edge may sit from the sentence edge it came from


def _words_in(cut: dict, words: list[dict]) -> list[dict]:
    return [w for w in words if w["end"] > cut["start"] and w["start"] < cut["end"]]


def audit(cuts: list[dict], transcript: dict, *, target: float | None = None,
          vertical: bool | None = None, render_report: dict | None = None,
          director: dict | None = None, signals: dict | None = None) -> dict:
    words = transcript.get("words", [])
    sentences = transcript.get("sentences", [])
    by_id = {int(s["id"]): s for s in sentences}
    violations: list[str] = []
    rows: list[dict] = []

    for c in cuts:
        inside = _words_in(c, words)
        starts_mid_word = [w["word"] for w in inside
                           if w["start"] + EPS < c["start"] < w["end"] - EPS]
        ends_mid_word = [w["word"] for w in inside
                         if w["start"] + EPS < c["end"] < w["end"] - EPS]

        start_off = min((abs(c["start"] - s["start"]) for s in sentences), default=99.0)
        end_off = min((abs(c["end"] - s["end"]) for s in sentences), default=99.0)

        # the words inside the cut must belong to the sentences the cut claims
        claimed = [by_id[i] for i in range(c.get("start_sentence", 0),
                                           c.get("end_sentence", -1) + 1) if i in by_id]
        outside = [w["word"] for w in inside
                   if claimed and not any(s["start"] - EPS <= w["start"]
                                          and w["end"] <= s["end"] + EPS for s in claimed)]

        row = {
            "index": c["index"],
            "start": c["start"],
            "end": c["end"],
            "duration": round(c["end"] - c["start"], 3),
            "text": c.get("text", "")[:90],
            "words": len(inside),
            "starts_mid_word": starts_mid_word,
            "ends_mid_word": ends_mid_word,
            "start_sentence_off": round(start_off, 3),
            "end_sentence_off": round(end_off, 3),
            "words_outside_sentences": outside,
        }
        if starts_mid_word:
            violations.append(f"cut #{c['index']} starts inside word(s) {starts_mid_word}")
        if ends_mid_word:
            violations.append(f"cut #{c['index']} ends inside word(s) {ends_mid_word}")
        if start_off > ALIGN_TOL:
            violations.append(f"cut #{c['index']} starts {start_off:.2f}s off any sentence start")
        if end_off > ALIGN_TOL:
            violations.append(f"cut #{c['index']} ends {end_off:.2f}s off any sentence end")
        if outside:
            violations.append(f"cut #{c['index']} contains words from another sentence: {outside}")
        rows.append(row)

    total = round(sum(r["duration"] for r in rows), 3)
    ordered = sorted(rows, key=lambda r: r["start"])
    overlaps = [
        {"a": a["index"], "b": b["index"],
         "seconds": round(min(a["end"], b["end"]) - max(a["start"], b["start"]), 3)}
        for a, b in zip(ordered, ordered[1:]) if a["end"] > b["start"] + 0.001
    ]
    if overlaps:
        violations.append(f"{len(overlaps)} overlapping cut(s) on the source timeline")

    result: dict = {
        "cuts": len(rows),
        "total_duration": total,
        "duration_range": [round(min((r["duration"] for r in rows), default=0), 2),
                           round(max((r["duration"] for r in rows), default=0), 2)],
        "overlaps": overlaps,
        "cuts_rows": rows,
    }

    if target:
        lo, hi = target * 0.75, target * 1.25
        result["budget"] = {"target": target, "allowed": [round(lo, 1), round(hi, 1)],
                            "actual": total, "ok": lo <= total <= hi}
        if not result["budget"]["ok"]:
            violations.append(f"total {total}s outside the {lo:.0f}-{hi:.0f}s budget")

    if render_report:
        res = render_report.get("resolution")
        result["render"] = {"resolution": res,
                            "drift": render_report.get("drift"),
                            "music": render_report.get("music"),
                            "captions": bool(render_report.get("captions"))}
        if abs(float(render_report.get("drift") or 0.0)) > 0.15:
            violations.append(f"A/V drift {render_report.get('drift')}s exceeds 0.15s")
        if vertical is not None:
            want = "1080x1920" if vertical else None
            result["render"]["framing_ok"] = (res == want) if want else bool(res)
            if want and res != want:
                violations.append(f"framing {res} but {want} was requested")

    if cuts:
        hooks = [c for c in cuts if c.get("role") == "hook"]
        hook = hooks[0] if hooks else None
        result["hook"] = {
            "role_present": hook is not None,
            "start": hook["start"] if hook else None,
            "is_earliest_cut": bool(hook and hook["start"] == ordered[0]["start"]),
            "chronological_rank": next((i for i, r in enumerate(ordered)
                                        if hook and r["index"] == hook["index"]), None),
        }
        if hook is None:
            violations.append("no cut is flagged as the hook")

        # if the director flagged more than one moment as the hook, the strongest wins
        raw = (director or {}).get("raw_cuts") or []
        flagged = [c for c in raw if str(c.get("role", "")).lower() == "hook"]
        if len(flagged) > 1:
            best = max(flagged, key=lambda c: float(c.get("score") or 0.0))
            result["hook"]["flagged"] = len(flagged)
            result["hook"]["chosen_is_strongest_flagged"] = (
                best.get("start_sentence") == hook["start_sentence"])
            if not result["hook"]["chosen_is_strongest_flagged"]:
                violations.append("hook is not the strongest flagged moment")

        if signals:
            per_second = signals.get("per_second") or []
            def excite(c):
                lo, hi = int(c["start"]), max(int(c["start"]) + 1, int(c["end"]))
                rows_ = per_second[lo:hi]
                return round(max((r.get("excitement", 0.0) for r in rows_), default=0.0), 3)
            scores = {c["index"]: excite(c) for c in cuts}
            ranked = sorted(scores.values(), reverse=True)
            if hook:
                result["hook"]["excitement"] = scores.get(hook["index"])
                result["hook"]["excitement_rank"] = ranked.index(
                    scores.get(hook["index"], 0.0)) + 1
                result["hook"]["cut_excitement"] = scores

    result["violations"] = violations
    result["ok"] = not violations
    return result


def audit_workdir(video: str | Path, *, work_root: str | Path | None = None) -> dict:
    """Load whatever a `flowcut run` left in work/<slug>/ and audit it."""
    from .config import work_dir

    wd = work_dir(Path(video).resolve()) if work_root is None else Path(work_root)
    cuts_doc = json.loads((wd / "cuts.json").read_text(encoding="utf-8"))
    transcript = json.loads((wd / "transcript.json").read_text(encoding="utf-8"))
    render_path = wd / "render" / "render_report.json"
    director_path = wd / "director.json"
    signals_path = wd / "signals.json"
    return audit(
        cuts_doc["cuts"], transcript,
        target=cuts_doc.get("target"),
        vertical=cuts_doc.get("vertical"),
        render_report=json.loads(render_path.read_text(encoding="utf-8")) if render_path.exists() else None,
        director=json.loads(director_path.read_text(encoding="utf-8")) if director_path.exists() else None,
        signals=json.loads(signals_path.read_text(encoding="utf-8")) if signals_path.exists() else None,
    )
