"""Batch nucleus segmentation for one or more folders of H&E images.

    segment_folder.sh /path/to/images [more_folders ...] [options]

Outputs go to a sibling folder named ``<input>_segment``; each image gets its
own sub-folder. Images whose ``run_metrics.json`` already exists are skipped
unless ``--force`` is given.

Layout:
    parent/
      images/                     input
      images_segment/             output
        <image stem>/
          run_metrics.json        completion marker (written atomically at end)
          nucleus_instance_mask.tif      (only with --rasterize)
          nucleus_segmentations.geojson  (only with --geojson)
          panels.jpg              (only when a mask exists)
          panels_regions.json     (only when a mask exists)
        counts.csv                one row per image
        regions.csv               one row per random region
"""

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))

from heseg.pipeline import SegmentConfig, run_segment  # noqa: E402
from make_panels import make_panels  # noqa: E402

EXTS = {".tif", ".tiff", ".svs", ".btf", ".jpg", ".jpeg", ".png"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="+", help="one or more folders containing H&E images")
    p.add_argument("--model-dir", default=str(KIT / "model/stardist_models/latest"))
    p.add_argument("--provider", default="auto")
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument(
        "--nms-procs",
        type=int,
        default=0,
        help="NMS worker processes: 0 = auto (2-4, contention-aware), 1 = serial, >1 = fixed",
    )
    p.add_argument(
        "--intra-threads",
        type=int,
        default=0,
        help="ORT intra-op threads (0 = all cores); only affects CPU EP",
    )
    p.add_argument("--candidates", default="peaks", choices=["peaks", "dense"])
    p.add_argument("--rasterize", action="store_true", help="also write nucleus_instance_mask.tif")
    p.add_argument("--geojson", action="store_true", help="also write nucleus_segmentations.geojson")
    p.add_argument("--dup-dist", type=float, default=2.0)
    p.add_argument("--regions", type=int, default=30)
    p.add_argument("--region-size", type=int, default=500)
    p.add_argument("--force", action="store_true", help="re-segment even if outputs exist")
    p.add_argument("--limit", type=int, default=None, help="only first N images")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def write_csvs(out_dir, rows):
    with (out_dir / "counts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "image", "status", "nuclei_total", "width", "height",
            "runtime_s", "regions", "region_counts",
        ])
        for r in rows:
            w.writerow([
                r["image"], r["status"], r["nuclei_total"], r["width"], r["height"],
                r["runtime_s"], r["regions"], ";".join(str(c) for c in r["counts"]),
            ])

    with (out_dir / "regions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "region_id", "x", "y", "size", "nuclei"])
        for r in rows:
            for i, (x, y, k) in enumerate(r["picked"], start=1):
                w.writerow([r["image"], i, x, y, r["region_size"], k])


def process_folder(inp: Path, a) -> list:
    out_dir = inp.parent / (inp.name + "_segment")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in inp.iterdir() if p.suffix.lower() in EXTS)
    if a.limit:
        images = images[: a.limit]
    if not images:
        print(f"no images found in {inp}")
        return []
    print(f"input : {inp}")
    print(f"output: {out_dir}")
    print(f"images: {len(images)}")

    rows = []
    for idx, img in enumerate(images, 1):
        stem = img.stem
        od = out_dir / stem
        metrics_path = od / "run_metrics.json"
        mask_path = od / "nucleus_instance_mask.tif"
        panel_path = od / "panels.jpg"
        regions_path = od / "panels_regions.json"

        t0 = time.time()
        if not a.force and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            status = "skipped"
            if not a.quiet:
                print(f"[{idx}/{len(images)}] skip {img.name} (already segmented)")
        else:
            od.mkdir(parents=True, exist_ok=True)
            if not a.quiet:
                print(f"[{idx}/{len(images)}] segment {img.name}")
            cfg = SegmentConfig(
                image=str(img),
                out_dir=str(od),
                model_dir=a.model_dir,
                tile=a.tile,
                overlap=a.overlap,
                batch=a.batch,
                workers=a.workers,
                nms_procs=a.nms_procs,
                intra_threads=a.intra_threads,
                provider=a.provider,
                candidates=a.candidates,
                dup_dist=a.dup_dist,
                rasterize=a.rasterize,
                write_geojson=a.geojson,
                verbose=not a.quiet,
            )
            try:
                metrics = run_segment(cfg)
                status = "done"
                (od / "error.txt").unlink(missing_ok=True)
                if not a.quiet:
                    print(
                        f"[{idx}/{len(images)}] done {img.name}: "
                        f"{metrics.get('nuclei')} nuclei in {time.time() - t0:.1f}s"
                    )
            except Exception as exc:
                status = "failed"
                metrics = {}
                msg = f"{type(exc).__name__}: {exc}"
                try:
                    (od / "error.txt").write_text(msg + "\n", encoding="utf-8")
                    for name in ("nucleus_instance_mask.tif", "nucleus_segmentations.geojson",
                                 "run_metrics.json", "run_metrics.json.tmp", ".mask.dat",
                                 "panels.jpg", "panels_regions.json"):
                        (od / name).unlink(missing_ok=True)
                except OSError:
                    pass
                print(f"[{idx}/{len(images)}] FAILED {img.name}: {msg}", file=sys.stderr, flush=True)

        picked = []
        if status == "failed":
            pass
        elif not mask_path.exists():
            # Mask rasterisation is opt-in; without a mask no panels are built.
            panel_path.unlink(missing_ok=True)
            regions_path.unlink(missing_ok=True)
        elif a.force or not (panel_path.exists() and regions_path.exists()):
            seed = zlib.crc32(img.name.encode("utf-8"))
            if not a.quiet:
                print(f"    panels: {a.regions} regions")
            picked = make_panels(img, mask_path, od / "panels", a.regions, a.region_size, seed)
        else:
            picked = json.loads(regions_path.read_text(encoding="utf-8"))

        h, w = metrics.get("image_size", [None, None])
        rows.append(
            {
                "image": img.name,
                "status": status,
                "nuclei_total": metrics.get("nuclei"),
                "width": w,
                "height": h,
                "runtime_s": round(time.time() - t0, 1),
                "regions": len(picked),
                "counts": [k for _, _, k in picked],
                "picked": picked,
                "region_size": a.region_size,
            }
        )
        write_csvs(out_dir, rows)

    write_csvs(out_dir, rows)
    print(f"\nwrote {out_dir / 'counts.csv'}")
    for r in rows:
        if r["status"] != "skipped":
            print(f"  {r['image']}: {r['nuclei_total']} nuclei [{r['status']}]")
    return rows


def main(argv=None):
    # Flush every line so redirected output (nohup/log file) shows per-image
    # records in real time instead of only at process exit.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    a = parse_args(argv)
    ok = True
    for raw in a.input:
        inp = Path(raw).resolve()
        if not inp.is_dir():
            print(f"not a folder: {inp}")
            ok = False
            continue
        process_folder(inp, a)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
