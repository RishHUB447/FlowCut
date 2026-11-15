"""A cached stage must be invalidated when the settings behind it change."""
import json

import pytest

from flowcut import cache
from flowcut.api.jobs import settings_for
from flowcut.config import Cancelled, Settings


def test_fresh_matches_its_signature(tmp_path):
    path = tmp_path / "stage.json"
    path.write_text(json.dumps({**cache.meta(stage="transcript", max_seconds=None),
                                "words": []}), encoding="utf-8")
    assert cache.fresh(path, stage="transcript", max_seconds=None)
    assert not cache.fresh(path, stage="transcript", max_seconds=90)
    assert not cache.fresh(path, stage="audio", max_seconds=None)


def test_missing_or_corrupt_cache_is_never_fresh(tmp_path):
    missing = tmp_path / "nope.json"
    assert not cache.fresh(missing)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert not cache.fresh(broken)


def test_cache_version_bump_invalidates_everything(tmp_path):
    path = tmp_path / "stage.json"
    path.write_text(json.dumps({"_meta": {"stage": "faces", "cache_version": -1}}), encoding="utf-8")
    assert not cache.fresh(path, stage="faces")


def test_progress_is_forwarded_and_clamped():
    seen = []
    s = Settings()
    s.on_progress = lambda stage, pct: seen.append((stage, pct))
    s.report("transcribing speech", 41.7)
    s.report("reading faces", 140)
    assert seen == [("transcribing speech", 41), ("reading faces", 100)]


def test_a_cancel_tick_aborts_the_run():
    s = Settings()
    s.on_tick = lambda: True
    with pytest.raises(Cancelled):
        s.report("transcribing speech", 10)


def test_options_map_to_settings():
    s = settings_for({"target": 60, "format": "vertical", "provider": "offline"})
    assert s.target_seconds == 60
    assert s.vertical and s.vertical_mode == "pad"
    assert s.llm_provider == "offline"

    crop = settings_for({"format": "crop", "reroll": True})
    assert crop.vertical_mode == "crop"
    assert crop.force_stages == {"director"}

    forced = settings_for({"force": True})
    assert forced.force is True
