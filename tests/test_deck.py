"""Deck build smoke test: twelve slides, notes on every one, timed to fit."""

from pathlib import Path

from pptx import Presentation

from faregate import deck


def test_deck_builds_with_notes(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    repo = Path(__file__).parent.parent
    monkeypatch.chdir(repo)
    monkeypatch.setattr(deck, "OUT_DIR", tmp_path)
    monkeypatch.setattr(deck, "ASSETS", tmp_path / "assets")
    out = deck.build()
    prs = Presentation(str(out))
    assert len(prs.slides) == 12
    total_words = 0
    for s in prs.slides:
        words = len(s.notes_slide.notes_text_frame.text.split())
        assert words > 60  # every slide has real spoken notes
        total_words += words
    # 12 minutes at ~140 wpm with headroom either side.
    assert 1200 <= total_words <= 1750
