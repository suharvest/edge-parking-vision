#!/usr/bin/env python3
"""Build combined Global + CN YOLOX-Tiny plate detection dataset (COCO format).

Combines two clean, commercially auditable training sources (train-only; images
are never redistributed in repo or delivery artifacts):
  1. CCPD (CCPD2019 ccpd_base + CCPD2020 ccpd_green) — MIT License.
  2. Open Images V7 ``Vehicle registration plate`` (MID ``/m/01jfm_``) —
     images CC BY 2.0, bounding-box annotations CC BY 4.0.

All Open Images V7 images containing any ``IsGroupOf=1`` or ``IsDepiction=1``
plate box are dropped completely so unannotated plates inside groups never act
as false negatives. Remaining boxes are validated against image dimensions,
minimum pixel size (``w >= 12, h >= 6``), and aspect ratio (``0.5 <= w/h <= 10.0``).

Produces:
  - ``<out>/train2017/`` + ``<out>/annotations/instances_train2017.json``
  - ``<out>/val2017/`` + ``<out>/annotations/instances_val2017.json``
  - ``<out>/annotations/instances_val_ccpd.json`` (CN-only held-out split)
  - ``<out>/annotations/instances_val_openimages.json`` (Global-only held-out split)
  - ``<out>/dataset_manifest.json`` (exact counts, dropped stats, 3-layer license metadata)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

PLATE_MID = "/m/01jfm_"
OID_CSV_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
OID_S3_BASE = "https://open-images-dataset.s3.amazonaws.com"


def _download_file(url: str, dst: Path, timeout: float = 30.0, retries: int = 3) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "edge-parking-vision-dataset/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
            if tmp.stat().st_size > 0:
                tmp.replace(dst)
                return True
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 == retries:
                return False
    return False


def parse_oid_csv(csv_path: Path, plate_mid: str = PLATE_MID) -> tuple[dict[str, list[tuple[float, float, float, float]]], dict[str, int]]:
    """Parse an Open Images bbox CSV and return clean normalized boxes per ImageID."""
    raw_by_img: dict[str, list[tuple[float, float, float, float]]] = {}
    bad_imgs: set[str] = set()
    stats = {
        "raw_rows": 0,
        "raw_images": 0,
        "dropped_group_or_depict_images": 0,
        "dropped_invalid_norm_boxes": 0,
    }
    seen_imgs: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["LabelName"] != plate_mid:
                continue
            stats["raw_rows"] += 1
            img_id = row["ImageID"]
            seen_imgs.add(img_id)
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                bad_imgs.add(img_id)
                continue
            try:
                x1 = float(row["XMin"])
                x2 = float(row["XMax"])
                y1 = float(row["YMin"])
                y2 = float(row["YMax"])
            except ValueError:
                stats["dropped_invalid_norm_boxes"] += 1
                continue
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                stats["dropped_invalid_norm_boxes"] += 1
                continue
            raw_by_img.setdefault(img_id, []).append((x1, y1, x2, y2))

    stats["raw_images"] = len(seen_imgs)
    stats["dropped_group_or_depict_images"] = len(bad_imgs)
    clean = {img_id: boxes for img_id, boxes in raw_by_img.items() if img_id not in bad_imgs and boxes}
    stats["clean_candidate_images"] = len(clean)
    stats["clean_candidate_boxes"] = sum(len(v) for v in clean.values())
    return clean, stats


def fetch_and_validate_oid_split(
    split: str,
    candidates: dict[str, list[tuple[float, float, float, float]]],
    img_cache_dir: Path,
    *,
    max_images: int = 0,
    seed: int = 42,
    workers: int = 32,
    min_box_w: float = 12.0,
    min_box_h: float = 6.0,
    min_aspect: float = 0.5,
    max_aspect: float = 10.0,
    max_side: int = 1280,
) -> tuple[list[tuple[Path, int, int, list[list[float]]]], dict[str, int]]:
    """Download Open Images split from public AWS S3 and validate image + pixel boxes."""
    img_ids = sorted(candidates.keys())
    if max_images > 0 and len(img_ids) > max_images:
        rng = random.Random(seed)
        rng.shuffle(img_ids)
        img_ids = sorted(img_ids[:max_images])

    split_dir = img_cache_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "requested_images": len(img_ids),
        "download_failed": 0,
        "corrupt_or_tiny_images": 0,
        "dropped_anomalous_boxes": 0,
        "dropped_empty_after_box_filter": 0,
        "kept_images": 0,
        "kept_boxes": 0,
    }

    def _process_one(img_id: str):
        dst = split_dir / f"{img_id}.jpg"
        url = f"{OID_S3_BASE}/{split}/{img_id}.jpg"
        if not dst.is_file() or dst.stat().st_size == 0:
            if not _download_file(url, dst, timeout=20.0, retries=3):
                return ("dl_fail", img_id, None)
        try:
            with Image.open(dst) as im:
                im.load()
                w, h = im.size
                if w < 64 or h < 64:
                    return ("corrupt", img_id, None)
                if max_side > 0 and max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    nw, nh = max(64, round(w * scale)), max(64, round(h * scale))
                    im = im.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
                    im.save(dst, format="JPEG", quality=90)
                    w, h = nw, nh
        except Exception:
            if dst.exists():
                dst.unlink()
            return ("corrupt", img_id, None)

        kept_boxes: list[list[float]] = []
        dropped_boxes = 0
        for x1n, y1n, x2n, y2n in candidates[img_id]:
            x1 = max(0.0, min(float(w), x1n * w))
            y1 = max(0.0, min(float(h), y1n * h))
            x2 = max(0.0, min(float(w), x2n * w))
            y2 = max(0.0, min(float(h), y2n * h))
            bw, bh = x2 - x1, y2 - y1
            if bw < min_box_w or bh < min_box_h:
                dropped_boxes += 1
                continue
            aspect = bw / bh
            if not (min_aspect <= aspect <= max_aspect):
                dropped_boxes += 1
                continue
            kept_boxes.append([round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)])

        if not kept_boxes:
            return ("empty", img_id, dropped_boxes)
        return ("ok", dst, (w, h, kept_boxes, dropped_boxes))

    results: list[tuple[Path, int, int, list[list[float]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(_process_one, img_ids), 1):
            status = res[0]
            if status == "dl_fail":
                stats["download_failed"] += 1
            elif status == "corrupt":
                stats["corrupt_or_tiny_images"] += 1
            elif status == "empty":
                stats["dropped_anomalous_boxes"] += int(res[2])
                stats["dropped_empty_after_box_filter"] += 1
            elif status == "ok":
                path = res[1]
                w, h, boxes, dropped = res[2]
                stats["dropped_anomalous_boxes"] += dropped
                stats["kept_images"] += 1
                stats["kept_boxes"] += len(boxes)
                results.append((path, w, h, boxes))
            if idx % 2000 == 0 or idx == len(img_ids):
                print(
                    f"[oid:{split}] {idx}/{len(img_ids)} kept={stats['kept_images']} "
                    f"boxes={stats['kept_boxes']} dl_fail={stats['download_failed']}",
                    flush=True,
                )
    return results, stats


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_ccpd_coco_entries(
    coco_json: Path,
    img_root: Path,
    *,
    max_blue: int = 0,
    max_green: int = 0,
    seed: int = 42,
) -> tuple[list[tuple[Path, str, int, int, list[list[float]]]], dict[str, int]]:
    """Load CCPD COCO JSON (from build_det_dataset.py) with stratified blue/green caps."""
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    anns_by_img: dict[int, list[list[float]]] = {}
    for a in data["annotations"]:
        bbox = a["bbox"]
        if bbox[2] >= 10.0 and bbox[3] >= 5.0:
            anns_by_img.setdefault(a["image_id"], []).append(bbox)

    blue, green = [], []
    for im in data["images"]:
        boxes = anns_by_img.get(im["id"], [])
        if not boxes:
            continue
        src = img_root / im["file_name"]
        if not src.is_file():
            continue
        item = (src, im["file_name"], int(im["width"]), int(im["height"]), boxes)
        if im["file_name"].startswith("g/"):
            green.append(item)
        else:
            blue.append(item)

    rng = random.Random(seed)
    if max_blue > 0 and len(blue) > max_blue:
        rng.shuffle(blue)
        blue = blue[:max_blue]
    if max_green > 0 and len(green) > max_green:
        rng.shuffle(green)
        green = green[:max_green]

    combined = blue + green
    stats = {
        "ccpd_blue_images": len(blue),
        "ccpd_green_images": len(green),
        "ccpd_total_images": len(combined),
        "ccpd_total_boxes": sum(len(x[4]) for x in combined),
    }
    return combined, stats


def write_coco_split(
    out_dir: Path,
    split_name: str,
    ann_filename: str,
    entries: list[tuple[Path, str, int, int, list[list[float]]]],
) -> tuple[int, int]:
    """Write images (linked into out_dir/split_name) and COCO JSON annotation file."""
    img_dir = out_dir / split_name
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "plate", "supercategory": "none"}]

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for img_id, (src, rel, w, h, boxes) in enumerate(entries, 1):
        link_or_copy(src, img_dir / rel)
        images.append({"id": img_id, "file_name": rel, "width": w, "height": h})
        for bbox in boxes:
            x, y, bw, bh = bbox
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(float(x), 2), round(float(y), 2), round(float(bw), 2), round(float(bh), 2)],
                "area": round(float(bw * bh), 2),
                "iscrowd": 0,
            })
            ann_id += 1

    payload = {"images": images, "annotations": annotations, "categories": cats}
    (ann_dir / ann_filename).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return len(images), len(annotations)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output COCO dataset directory")
    ap.add_argument("--oid-cache", type=Path, required=True, help="Cache dir for Open Images V7 CSVs & JPEGs")
    ap.add_argument("--ccpd-dir", type=Path, default=None, help="Existing CCPD COCO dir (train2017/val2017/annotations)")
    ap.add_argument("--oid-max-train", type=int, default=15000, help="Max Open Images V7 train images (0=all)")
    ap.add_argument("--oid-max-val", type=int, default=0, help="Max Open Images V7 validation images (0=all)")
    ap.add_argument("--ccpd-max-train-blue", type=int, default=12000)
    ap.add_argument("--ccpd-max-train-green", type=int, default=4000)
    ap.add_argument("--ccpd-max-val-blue", type=int, default=1000)
    ap.add_argument("--ccpd-max-val-green", type=int, default=500)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1280, help="Downscale oversized OID images (0=disable)")
    args = ap.parse_args()

    args.oid_cache.mkdir(parents=True, exist_ok=True)
    csv_dir = args.oid_cache / "csv"
    img_cache = args.oid_cache / "images"

    manifest: dict[str, Any] = {
        "dataset": "plate_det_global_v1",
        "class_contract": {"num_classes": 1, "categories": [{"id": 1, "name": "plate"}]},
        "seed": args.seed,
        "sources": {
            "ccpd": {
                "name": "CCPD2019 (ccpd_base) + CCPD2020 (ccpd_green)",
                "license_data": "MIT License (https://github.com/detectRecog/CCPD/blob/master/LICENSE)",
                "redistribution": "train-only; original images are NEVER redistributed",
            },
            "open_images_v7": {
                "name": "Open Images Dataset V7 — Vehicle registration plate (/m/01jfm_)",
                "csv_urls": {k: OID_CSV_URLS[k] for k in ("train", "validation")},
                "image_source": OID_S3_BASE,
                "license_images": "CC BY 2.0 (original Flickr authors)",
                "license_annotations": "CC BY 4.0 (Google LLC)",
                "redistribution": "bbox train/val only; original images are NEVER redistributed",
            },
        },
        "stats": {},
    }

    # 1. Open Images V7 train & validation (official disjoint splits)
    oid_entries: dict[str, list[tuple[Path, str, int, int, list[list[float]]]]] = {}
    for split, max_n in (("train", args.oid_max_train), ("validation", args.oid_max_val)):
        csv_path = csv_dir / f"{split}-annotations-bbox.csv"
        print(f"[oid:{split}] ensuring CSV {csv_path} ...", flush=True)
        if not _download_file(OID_CSV_URLS[split], csv_path, timeout=120.0, retries=3):
            raise RuntimeError(f"failed to download {OID_CSV_URLS[split]}")
        cands, parse_stats = parse_oid_csv(csv_path)
        print(f"[oid:{split}] parsed: {parse_stats}", flush=True)
        raw_items, dl_stats = fetch_and_validate_oid_split(
            split,
            cands,
            img_cache,
            max_images=max_n,
            seed=args.seed,
            workers=args.workers,
            max_side=args.max_side,
        )
        oid_entries[split] = [
            (p, f"oid/{split}/{p.name}", w, h, boxes) for (p, w, h, boxes) in raw_items
        ]
        manifest["stats"][f"oid_{split}_parse"] = parse_stats
        manifest["stats"][f"oid_{split}_fetch"] = dl_stats

    # 2. Optional CCPD train & val
    ccpd_train: list[tuple[Path, str, int, int, list[list[float]]]] = []
    ccpd_val: list[tuple[Path, str, int, int, list[list[float]]]] = []
    if args.ccpd_dir is not None:
        ccpd_train_raw, st_tr = load_ccpd_coco_entries(
            args.ccpd_dir / "annotations/instances_train2017.json",
            args.ccpd_dir / "train2017",
            max_blue=args.ccpd_max_train_blue,
            max_green=args.ccpd_max_train_green,
            seed=args.seed,
        )
        ccpd_val_raw, st_va = load_ccpd_coco_entries(
            args.ccpd_dir / "annotations/instances_val2017.json",
            args.ccpd_dir / "val2017",
            max_blue=args.ccpd_max_val_blue,
            max_green=args.ccpd_max_val_green,
            seed=args.seed,
        )
        ccpd_train = [(p, f"ccpd/{rel}", w, h, boxes) for (p, rel, w, h, boxes) in ccpd_train_raw]
        ccpd_val = [(p, f"ccpd/{rel}", w, h, boxes) for (p, rel, w, h, boxes) in ccpd_val_raw]
        manifest["stats"]["ccpd_train"] = st_tr
        manifest["stats"]["ccpd_val"] = st_va

    # 3. Emit combined train2017, combined val2017, and per-domain val JSONs
    train_all = ccpd_train + oid_entries["train"]
    val_all = ccpd_val + oid_entries["validation"]

    n_tr_im, n_tr_ann = write_coco_split(args.out, "train2017", "instances_train2017.json", train_all)
    n_va_im, n_va_ann = write_coco_split(args.out, "val2017", "instances_val2017.json", val_all)
    n_oid_va_im, n_oid_va_ann = write_coco_split(
        args.out, "val2017", "instances_val_openimages.json", oid_entries["validation"]
    )
    if ccpd_val:
        n_ccpd_va_im, n_ccpd_va_ann = write_coco_split(
            args.out, "val2017", "instances_val_ccpd.json", ccpd_val
        )
    else:
        n_ccpd_va_im, n_ccpd_va_ann = 0, 0

    manifest["stats"]["combined"] = {
        "train2017_images": n_tr_im,
        "train2017_boxes": n_tr_ann,
        "val2017_images": n_va_im,
        "val2017_boxes": n_va_ann,
        "val_openimages_images": n_oid_va_im,
        "val_openimages_boxes": n_oid_va_ann,
        "val_ccpd_images": n_ccpd_va_im,
        "val_ccpd_boxes": n_ccpd_va_ann,
    }
    manifest_path = args.out / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE -> {args.out}")
    print(json.dumps(manifest["stats"]["combined"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
