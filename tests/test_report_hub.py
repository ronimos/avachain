"""report_hub: one bookmarkable page linking every slope's latest report (Ron, 2026-12-03).

Pins: it lists every slope published under forecasts/ and shots/forecasts/,
with links to latest/ (stable URLs), the newest cycle and the pending mark;
a slope with no latest report is absent; the write is atomic; runout_step's
refresh never raises and does nothing without a publish_root.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "avachain"))
import report_hub as rh  # noqa: E402
import runout_step as rs  # noqa: E402


def _publish(root, sub, slope, dates, title, pending=False, files=("details.html",)):
    base = root / sub / slope
    for d in dates:
        (base / d).mkdir(parents=True)
        (base / d / "report.html").write_text("x")
    latest = base / "latest"
    latest.mkdir()
    body = f"<html><head><title>{title}</title></head><body>"
    body += rh.PENDING_MARK if pending else ""
    (latest / "report.html").write_text(body + "</body></html>")
    for f in files:
        (latest / f).write_text("x")
    (base / "index.html").write_text("archive")


def test_lists_every_slope_with_stable_latest_links(tmp_path):
    _publish(tmp_path, "forecasts", "Professor_PTC", ["20261202", "20261203"],
             "Little Professor runout forecast 2026-12-03", pending=True)
    _publish(tmp_path, "forecasts", "Widow", ["20261202"],
             "Widow runout forecast 2026-12-02", files=())
    _publish(tmp_path, "shots/forecasts", "Professor_PTC", ["20261203"],
             "Little Professor — explosive shots runout forecast 2026-12-03")
    page = rh.write_hub(tmp_path).read_text()

    assert 'href="forecasts/Professor_PTC/latest/report.html"' in page
    assert 'href="shots/forecasts/Professor_PTC/latest/report.html"' in page
    assert 'href="forecasts/Widow/latest/report.html"' in page
    assert 'href="forecasts/Professor_PTC/latest/details.html"' in page
    assert 'href="forecasts/Widow/latest/details.html"' not in page
    assert 'href="forecasts/Professor_PTC/"' in page          # archive
    # display names from the report title, shot suffix stripped: one row each
    assert page.count(">Little Professor</td>") == 1
    assert ">Widow</td>" in page
    # newest cycle, not the first folder
    assert 'data-cycle="20261203"' in page and "2026-12-03" in page
    assert 'data-cycle="20261202"' in page
    assert page.count("later days pending") == 1
    # Little Professor sorts before Widow
    assert page.index(">Little Professor<") < page.index(">Widow<")
    assert not list(tmp_path.glob(".index.html.*"))         # tmp file renamed away


def test_slope_without_latest_report_is_absent(tmp_path):
    (tmp_path / "forecasts" / "Sisters" / "20261203").mkdir(parents=True)
    page = rh.render(tmp_path)
    assert "Sisters" not in page
    assert "No report published yet." in page


def test_refresh_hub_without_publish_root_writes_nothing(tmp_path):
    rs.refresh_hub({"publish_root": None})
    assert not (tmp_path / "index.html").exists()


def test_refresh_hub_failure_is_not_fatal(tmp_path, capsys):
    rs.refresh_hub({"publish_root": str(tmp_path / "missing" / "dir")})
    assert "all-slopes page not rebuilt" in capsys.readouterr().err


def test_refresh_hub_writes_the_page(tmp_path):
    _publish(tmp_path, "forecasts", "Widow", ["20261203"], "Widow runout forecast 2026-12-03")
    rs.refresh_hub({"publish_root": str(tmp_path)})
    assert 'forecasts/Widow/latest/report.html' in (tmp_path / "index.html").read_text()
