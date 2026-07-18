"""Dashboard build smoke test: one command produces the full site."""

from pathlib import Path

from faregate import dashboard


def test_build_produces_site(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    repo = Path(__file__).parent.parent
    monkeypatch.chdir(repo)
    monkeypatch.setattr(dashboard, "OUT_DIR", tmp_path)
    out = dashboard.build()
    html = out.read_text()
    assert "knowledge version" in html
    assert "Quality-cost frontier".lower() in html.lower()
    svgs = list(tmp_path.glob("*.svg"))
    assert len(svgs) >= 7  # timeseries, findings, radar, 2x frontier, 2x arbitrage, by_team
    for svg in svgs:
        assert svg.stat().st_size > 1000
