import pytest

from app.render.quality import QUALITY, current_quality


def test_profiles_match_ruling():
    full, lite = QUALITY["full"], QUALITY["lite"]
    assert (full.unison_voices, full.reverb_lines, full.reverb_max_s, full.limiter_oversample) == (5, 8, 2.5, 4)
    assert (lite.unison_voices, lite.reverb_lines, lite.reverb_max_s, lite.limiter_oversample) == (3, 4, 1.2, 2)


def test_current_quality_default_and_env(monkeypatch):
    monkeypatch.delenv("RENDER_QUALITY", raising=False)
    assert current_quality().name == "full"
    monkeypatch.setenv("RENDER_QUALITY", "lite")
    assert current_quality() is QUALITY["lite"]


def test_current_quality_unknown_names_valid_ones(monkeypatch):
    monkeypatch.setenv("RENDER_QUALITY", "ultra")
    with pytest.raises(ValueError, match="full.*lite|lite.*full"):
        current_quality()
