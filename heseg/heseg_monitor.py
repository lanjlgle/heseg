#!/usr/bin/env python3
"""Monitor heseg segmentation progress across date / project folders.

Folder layout (input = root):

    spaceranger_cellsegment_out/
      2026.12.14/
        <project>/                 input images (*.tif, *.ome.tif)
        <project>_segment/         heseg outputs:
            <image stem>/run_metrics.json
        segment_batch.nohup
      2026.12.16/
        ...

Rules:
  * Only date-named folders on or after ``--since`` (default 2026-12-14) are
    counted; older folders used Space Ranger and are already complete.
    Non-date folders (e.g. ``新建文件夹``) are ignored.
  * A project folder is any directory under a date folder whose name does not
    end with ``_segment``.  Its top-level ``.tif`` / ``.tiff`` files are the
    images that need segmentation.  Projects with no tif are skipped.
  * If ``X.tif`` and ``X.ome.tif`` both exist, only ``X.tif`` is counted
    (``X.ome.tif`` is ignored).  An ``.ome.tif`` without a plain ``.tif``
    sibling is still counted.
  * An image is "done" when heseg's completion marker exists:
    ``<project>_segment/<image stem>/run_metrics.json``.  The marker is
    written atomically at the very end, so no mask/GeoJSON is required.
  * Output: ``<root>/HE_SEGMETNT_SUMMARY.xlsx`` with columns
    ``date, project, progress, status, updated_at``.
      - TOTAL row first: ``progress`` = ``done/total`` (e.g. ``3/5``);
        when ``status`` is ``complete`` (everything done) the status cell is
        filled green.
      - then one row per project.

Usage:
    python3 heseg_monitor.py /path/to/spaceranger_cellsegment_out --once
    python3 heseg_monitor.py /path/to/spaceranger_cellsegment_out --interval 600
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
import time
from pathlib import Path

SUMMARY_XLSX = "HE_SEGMETNT_SUMMARY.xlsx"
FIELDS = ["date", "project", "progress", "status", "updated_at"]
DEFAULT_SINCE = "2026-12-14"
# status -> (fill, font) colours, Excel "Good / Neutral / Bad" palette
STATUS_STYLE = {
    "complete": ("C6EFCE", "006100"),
    "in_progress": ("FFEB9C", "9C5700"),
    "not_started": ("FFC7CE", "9C0006"),
}

_DATE_RE = re.compile(r"^(\d{4})[.\-](\d{1,2})[.\-](\d{1,2})$")


def _is_tif(name: str) -> bool:
    if name.startswith("."):
        return False
    low = name.lower()
    return low.endswith(".tif") or low.endswith(".tiff")


def _parse_date(name: str) -> _dt.date | None:
    m = _DATE_RE.match(name)
    if not m:
        return None
    try:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _parse_since(value: str | None) -> _dt.date | None:
    if value is None:
        return None
    v = value.strip()
    if v.lower() in ("", "none", "all", "off", "0"):
        return None
    d = _parse_date(v)
    if d is None:
        raise SystemExit(f"invalid --since date: {value!r} (expected YYYY-MM-DD)")
    return d


def list_tifs(project_dir: Path) -> list[str]:
    """Top-level TIFF files; drop ``X.ome.tif`` when ``X.tif`` exists alongside."""
    names: dict[str, str] = {}
    try:
        with os.scandir(project_dir) as it:
            for entry in it:
                if entry.is_file() and _is_tif(entry.name):
                    names[entry.name.lower()] = entry.name
    except OSError:
        return []

    out: list[str] = []
    for low, name in names.items():
        if low.endswith(".ome.tif"):
            base = low[: -len(".ome.tif")] + ".tif"
        elif low.endswith(".ome.tiff"):
            base = low[: -len(".ome.tiff")] + ".tiff"
        else:
            base = None
        if base is not None and base in names:
            continue
        out.append(name)
    out.sort(key=str.lower)
    return out


def heseg_done(seg_dir: Path, image_name: str) -> bool:
    """Same check as segment_folder.py's skip logic.

    ``run_metrics.json`` is the single completion marker: written atomically
    as the last step of a successful run (mask/GeoJSON are optional outputs).
    """
    d = seg_dir / Path(image_name).stem
    return (d / "run_metrics.json").is_file()


def scan(root: Path, timestamp: str, since: _dt.date | None) -> list[dict]:
    rows: list[dict] = []
    date_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )
    for date_dir in date_dirs:
        if since is not None:
            d = _parse_date(date_dir.name)
            if d is None or d < since:
                continue
        try:
            entries = list(date_dir.iterdir())
        except OSError:
            continue
        projects = sorted(
            (
                p for p in entries
                if p.is_dir() and not p.name.startswith(".") and not p.name.endswith("_segment")
            ),
            key=lambda p: p.name,
        )
        for proj in projects:
            tifs = list_tifs(proj)
            if not tifs:
                continue
            seg = date_dir / (proj.name + "_segment")
            done = sum(1 for n in tifs if heseg_done(seg, n))
            total = len(tifs)
            if done == total:
                status = "complete"
            elif done:
                status = "in_progress"
            else:
                status = "not_started"
            rows.append(
                {
                    "date": date_dir.name,
                    "project": proj.name,
                    "progress": f"{done}/{total}",
                    "status": status,
                    "updated_at": timestamp,
                    "_done": done,
                    "_total": total,
                }
            )
    return rows


def summarize(rows: list[dict], timestamp: str) -> dict:
    total = sum(r["_total"] for r in rows)
    done = sum(r["_done"] for r in rows)
    if total == 0:
        status = "empty"
    elif done == total:
        status = "complete"
    elif done:
        status = "in_progress"
    else:
        status = "not_started"
    return {
        "date": "TOTAL",
        "project": "ALL",
        "progress": f"{done}/{total}",
        "status": status,
        "updated_at": timestamp,
    }


def write_summary(out_path: Path, rows: list[dict], total_row: dict) -> str | None:
    """Write the xlsx atomically.  Returns a warning string if the target could
    not be replaced (typically because it is open in Excel), else ``None``."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("openpyxl is required for the Excel output: pip install openpyxl") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "progress"

    ws.append(FIELDS)
    for c in ws[1]:
        c.font = Font(bold=True)

    ws.append([total_row[h] for h in FIELDS])
    for c in ws[2]:
        c.font = Font(bold=True)

    for r in rows:
        ws.append([r[h] for h in FIELDS])

    status_col = FIELDS.index("status") + 1
    for row_idx in range(2, ws.max_row + 1):
        cell = ws.cell(row=row_idx, column=status_col)
        style = STATUS_STYLE.get(cell.value or "")
        if style:
            fill_hex, font_hex = style
            cell.fill = PatternFill(start_color=fill_hex, end_color=fill_hex, fill_type="solid")
            cell.font = Font(bold=bool(cell.font.bold), color=font_hex)

    ws.freeze_panes = "A2"
    widths = [14, 60, 12, 14, 20]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    tmp = out_path.with_name(out_path.name + ".tmp")
    wb.save(tmp)
    fallback = out_path.with_name(out_path.stem + ".latest" + out_path.suffix)
    try:
        os.replace(tmp, out_path)
        # main file replaced: drop a stale fallback from an earlier locked run
        try:
            fallback.unlink()
        except OSError:
            pass
        return None
    except OSError as exc:
        # target is open in Excel / WPS over the share: keep the fresh data in
        # a fallback file and retry on the next scan
        try:
            os.replace(tmp, fallback)
            kept = fallback.name
        except OSError:
            kept = tmp.name
        return (
            f"cannot replace {out_path.name} ({exc.strerror or exc}); it is probably "
            f"open in Excel — wrote {kept} instead; will retry next scan"
        )


def run_once(root: Path, out_path: Path, since: _dt.date | None, quiet: bool = False) -> dict:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = scan(root, ts, since)
    total_row = summarize(rows, ts)
    warning = write_summary(out_path, rows, total_row)
    if not quiet:
        print(
            f"[{ts}] progress={total_row['progress']} status={total_row['status']} "
            f"projects={len(rows)} -> {out_path}",
            flush=True,
        )
    if warning:
        print(f"[{ts}] WARNING: {warning}", file=sys.stderr, flush=True)
    return total_row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Monitor heseg progress and write HE_SEGMETNT_SUMMARY.xlsx",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", help="root folder containing date folders")
    p.add_argument("-o", "--output", default=None, help=f"summary xlsx path (default: <input>/{SUMMARY_XLSX})")
    p.add_argument("--since", default=DEFAULT_SINCE,
                   help=f"only count date folders on/after this date (default {DEFAULT_SINCE}; '' disables)")
    p.add_argument("--interval", type=int, default=600, help="seconds between scans (default 600 = 10 min)")
    p.add_argument("--once", action="store_true", help="scan once and exit")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    root = Path(a.input).expanduser().resolve()
    if not root.is_dir():
        print(f"not a folder: {root}", file=sys.stderr)
        return 2
    out_path = Path(a.output).expanduser().resolve() if a.output else root / SUMMARY_XLSX
    since = _parse_since(a.since)

    if a.once or a.interval <= 0:
        run_once(root, out_path, since, a.quiet)
        return 0

    while True:
        try:
            run_once(root, out_path, since, a.quiet)
        except Exception as exc:  # keep the daemon alive
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] scan failed: {exc}", file=sys.stderr, flush=True)
        try:
            time.sleep(a.interval)
        except KeyboardInterrupt:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
