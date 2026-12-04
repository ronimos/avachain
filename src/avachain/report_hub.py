"""report_hub.py — one bookmarkable page that links every slope's latest report.

The runout publishes each slope on its own, under the web root given by the
slope TOML's [runout] publish_root:

    <root>/forecasts/<slope>/latest/report.html          model forecast
    <root>/shots/forecasts/<slope>/latest/report.html    explosive shots

so a forecaster needed one bookmark per slope and per set, and <root>/ itself
was Apache's bare directory listing. This writes <root>/index.html: one row per
slope, its cycle date, when it was published, and links to the model and shot
reports (latest/, so the links never change) and to the dated archive.

It is rebuilt from the web tree alone, after every runout run (runout_step,
inside the host-wide runout lock, so two slopes never write it at once), and
written atomically, so a reader never gets half a page. It reads only what is
published: a slope whose runout never published is simply absent.

The page marks, in the browser, a row whose newest cycle is older than the one
due by now (DUE_AFTER_UTC_MIDNIGHT_S), so a bookmark opened in the morning
shows which slope did not run, even though the page was written hours earlier.

    python src/avachain/report_hub.py /home/www/html/ron/runout_forecast
"""
from __future__ import annotations

import html
import os
import re
import sys
from datetime import datetime
from pathlib import Path

PENDING_MARK = "<!-- avachain:pending -->"     # cycle_products: a later day not run yet
# A cycle (its UTC date D) is due by D 12:15 UTC: the last report check is
# Widow's, 05:15 local (12:15 UTC in MST, 11:15 in MDT). Before that the
# previous cycle is still the current one, so the page does not flag every
# slope red from 00 UTC (17:00 local) until the nightly reports land.
DUE_AFTER_UTC_MIDNIGHT_S = 12 * 3600 + 15 * 60
SETS = (("model", Path("forecasts")), ("shots", Path("shots") / "forecasts"))
_TITLE = re.compile(r"<title>(.*?)</title>", re.S | re.I)
_TITLE_TAIL = re.compile(r"\s*(—\s*explosive shots\s*)?runout forecast.*$", re.I)


def _dates(slope_dir: Path) -> list[str]:
    """Dated cycle folders (YYYYMMDD) under one slope, newest first."""
    return sorted((d.name for d in slope_dir.iterdir()
                   if d.is_dir() and d.name.isdigit() and len(d.name) == 8),
                  reverse=True)


def _entry(slope_dir: Path) -> dict | None:
    """What the hub shows for one slope's set, or None when nothing is published."""
    report = slope_dir / "latest" / "report.html"
    if not report.is_file():
        return None
    text = report.read_text(errors="replace")
    m = _TITLE.search(text)
    name = _TITLE_TAIL.sub("", html.unescape(m.group(1))).strip() if m else ""
    dates = _dates(slope_dir)
    return {
        "name": name or slope_dir.name,
        "cycle": dates[0] if dates else None,
        "published": datetime.fromtimestamp(report.stat().st_mtime).astimezone(),
        "pending": PENDING_MARK in text,
        "has": {f for f in ("details.html", "viewer.html")
                if (slope_dir / "latest" / f).is_file()},
        "archive": (slope_dir / "index.html").is_file(),
    }


def collect(web_root: Path) -> dict:
    """{slope: {'model': entry|None, 'shots': entry|None}} for every published slope."""
    web_root = Path(web_root)
    out: dict = {}
    for set_name, sub in SETS:
        base = web_root / sub
        if not base.is_dir():
            continue
        for slope_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            e = _entry(slope_dir)
            if e is not None:
                out.setdefault(slope_dir.name, {"model": None, "shots": None})[set_name] = e
    return out


def _links(rel: str, e: dict) -> str:
    parts = [f'<a href="{rel}/latest/report.html"><b>report</b></a>']
    for f, label in (("details.html", "details"), ("viewer.html", "viewer")):
        if f in e["has"]:
            parts.append(f'<a href="{rel}/latest/{f}">{label}</a>')
    if e["archive"]:
        parts.append(f'<a href="{rel}/">archive</a>')
    return " · ".join(parts)


def _cell(rel: str, e: dict | None) -> str:
    if e is None:
        return '<td class="l">-</td><td class="l">-</td>'
    cyc = e["cycle"] or ""
    shown = f"{cyc[:4]}-{cyc[4:6]}-{cyc[6:]}" if cyc else "?"
    status = ' <span class="pend">later days pending</span>' if e["pending"] else ""
    return (f'<td class="l cycle" data-cycle="{cyc}">{shown}'
            f'<br><small>published {e["published"]:%Y-%m-%d %H:%M %Z}</small>{status}'
            f'<span class="stale"></span></td>'
            f'<td class="l">{_links(rel, e)}</td>')


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Cache-Control" content="no-cache">
<title>Runout forecasts — all slopes</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5em; color: #222; }}
h1 {{ font-size: 1.3em; letter-spacing: .03em; }}
table {{ border-collapse: collapse; }}
th, td {{ border-bottom: 1px solid #ddd; padding: .45em .8em; vertical-align: top; }}
th {{ background: #f3f3f3; text-align: left; }}
td.slope {{ font-weight: 600; }}
small {{ color: #666; }}
.pend {{ color: #8a5a00; font-size: .85em; }}
.stale {{ color: #b00020; font-weight: 600; font-size: .85em; }}
a {{ color: #0645ad; }}
.meta {{ margin-top: 1.2em; color: #666; font-size: .85em; }}
</style></head>
<body>
<h1>RUNOUT FORECASTS — ALL SLOPES</h1>
<table>
<thead><tr><th>Slope</th><th>Model cycle</th><th>Model forecast</th>
<th>Shots cycle</th><th>Explosive shots</th></tr></thead>
<tbody>
{rows}
</tbody></table>
<div class="meta">The links always open the newest published report, so this page is the
one to bookmark. A cycle date is the UTC date (the nightly run starts the evening
before). A red note marks a slope whose newest report is older than the cycle that
should be out by now (each cycle is due by 12:15 UTC of its date, after the last report check). Page rebuilt {built:%Y-%m-%d %H:%M %Z}
after each runout run.</div>
<script>
(function () {{
  var d = new Date(Date.now() - {due_ms});
  var due = d.getUTCFullYear() * 10000 + (d.getUTCMonth() + 1) * 100 + d.getUTCDate();
  document.querySelectorAll('td.cycle').forEach(function (td) {{
    var c = parseInt(td.dataset.cycle, 10);
    if (c && c < due) td.querySelector('.stale').textContent = ' \\u2014 overdue: newer cycle expected';
  }});
}})();
</script>
</body></html>
"""


def render(web_root: Path, now: datetime | None = None) -> str:
    slopes = collect(web_root)
    rows = []
    for slope, sets in sorted(slopes.items(),
                              key=lambda kv: (kv[1]["model"] or kv[1]["shots"])["name"].lower()):
        name = (sets["model"] or sets["shots"])["name"]
        rows.append(f'<tr><td class="l slope">{html.escape(name)}</td>'
                    + _cell(f"forecasts/{slope}", sets["model"])
                    + _cell(f"shots/forecasts/{slope}", sets["shots"]) + "</tr>")
    if not rows:
        rows.append('<tr><td colspan="5">No report published yet.</td></tr>')
    return PAGE.format(rows="\n".join(rows), due_ms=DUE_AFTER_UTC_MIDNIGHT_S * 1000, built=(now or datetime.now()).astimezone())


def write_hub(web_root) -> Path:
    """Write <web_root>/index.html atomically. Returns its path."""
    web_root = Path(web_root)
    out = web_root / "index.html"
    tmp = web_root / f".index.html.{os.getpid()}.tmp"
    tmp.write_text(render(web_root))
    os.chmod(tmp, 0o664)
    os.replace(tmp, out)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: report_hub.py <publish_root>")
    print(write_hub(sys.argv[1]))
