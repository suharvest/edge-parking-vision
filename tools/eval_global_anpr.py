#!/usr/bin/env python3
"""Evaluate Stage-1 YOLOX plate detectors & Stage-2 CCT OCR end-to-end (ORT).

Measures:
  1. Detection Recall@IoU>=0.5, Precision, and AP50 across:
     - North America synthetic suite (white, yellow, light, two-line)
     - Held-out Open Images V7 test split (real-world global plates)
     - Held-out CCPD val split (CN blue + green zero-regression)
  2. Crop margin statistics: fraction of matched detections where the predicted
     box (before and after ``stage2.expand``) clips left/right/top/bottom edges
     of the GT plate box (first/last character clipping risk).
  3. End-to-end Stage-1 -> crop(expand) -> Stage-2 ``slot_argmax`` OCR accuracy
     comparing ``cct_xs_v2_global`` vs ``cct_s_v2_global``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

GLOBAL_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"


def letterbox_bgr(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale


def decode_yolox(
    raw: np.ndarray,
    scale: float,
    orig_w: int,
    orig_h: int,
    *,
    input_size: int = 640,
    conf_thr: float = 0.25,
    nms_thr: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    """Decode raw YOLOX [1, 8400, 6] output matching vb-runtime yolox_decode."""
    preds = raw[0]  # [N, 6] -> cx, cy, w, h, obj, cls0
    grids = []
    expanded_strides = []
    for stride in (8, 16, 32):
        gh = input_size // stride
        gw = input_size // stride
        xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
    grids_arr = np.concatenate(grids, axis=0).astype(np.float32)
    strides_arr = np.concatenate(expanded_strides, axis=0)

    cx = (preds[:, 0] + grids_arr[:, 0]) * strides_arr[:, 0]
    cy = (preds[:, 1] + grids_arr[:, 1]) * strides_arr[:, 0]
    bw = np.exp(np.clip(preds[:, 2], -20.0, 20.0)) * strides_arr[:, 0]
    bh = np.exp(np.clip(preds[:, 3], -20.0, 20.0)) * strides_arr[:, 0]
    scores = preds[:, 4] * preds[:, 5]

    keep = scores >= conf_thr
    if not np.any(keep):
        return []
    cx, cy, bw, bh, scores = cx[keep], cy[keep], bw[keep], bh[keep], scores[keep]
    x1 = np.clip((cx - bw * 0.5) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - bh * 0.5) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + bw * 0.5) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + bh * 0.5) / scale, 0.0, float(orig_h))

    order = np.argsort(-scores)
    out: list[tuple[float, float, float, float, float]] = []
    while order.size > 0:
        i = int(order[0])
        out.append((float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(scores[i])))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, x2[i] - x1[i]) * max(0.0, y2[i] - y1[i])
        area_r = np.maximum(0.0, x2[rest] - x1[rest]) * np.maximum(0.0, y2[rest] - y1[rest])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = rest[iou <= nms_thr]
    return out


def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def expand_box(box: tuple[float, float, float, float], expand: float, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy = bw * expand, bh * expand
    return (max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy))


def slot_argmax_decode(probs: np.ndarray, alphabet: str = GLOBAL_ALPHABET, pad_char: str = "_") -> tuple[str, float, float]:
    arr = probs[0] if probs.ndim == 3 else probs
    chars = []
    confs = []
    for slot in range(arr.shape[0]):
        idx = int(np.argmax(arr[slot]))
        p = float(arr[slot, idx])
        ch = alphabet[idx]
        if ch == pad_char:
            continue
        chars.append(ch)
        confs.append(p)
    if not confs:
        return "", 0.0, 0.0
    return "".join(chars), float(np.mean(confs)), float(np.min(confs))


def run_ocr_crop(sess: ort.InferenceSession, img_bgr: np.ndarray, box: tuple[float, float, float, float]) -> tuple[str, float, float]:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 2, x2)), min(h, max(y1 + 2, y2))
    crop_rgb = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop_rgb, (128, 64), interpolation=cv2.INTER_LINEAR)
    inp = np.transpose(resized.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
    return slot_argmax_decode(out)


def compute_ap50(all_preds: list[tuple[int, float, tuple[float, float, float, float]]], gt_by_img: dict[int, list[tuple[float, float, float, float]]]) -> float:
    total_gt = sum(len(v) for v in gt_by_img.values())
    if total_gt == 0:
        return 0.0
    preds_sorted = sorted(all_preds, key=lambda x: -x[1])
    matched = {img_id: [False] * len(boxes) for img_id, boxes in gt_by_img.items()}
    tp = np.zeros(len(preds_sorted), dtype=np.float32)
    fp = np.zeros(len(preds_sorted), dtype=np.float32)
    for idx, (img_id, _score, pbox) in enumerate(preds_sorted):
        gts = gt_by_img.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            iou = box_iou_xyxy(pbox, gbox)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= 0.5 and best_j >= 0 and not matched[img_id][best_j]:
            tp[idx] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[idx] = 1.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / total_gt
    prec = cum_tp / np.maximum(1e-9, cum_tp + cum_fp)
    # 101-point COCO interpolation
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        mask = rec >= r
        ap += float(np.max(prec[mask])) if np.any(mask) else 0.0
    return ap / 101.0


def eval_detector_coco(
    det_sess: ort.InferenceSession,
    img_root: Path,
    coco_json: Path,
    *,
    conf_thr: float = 0.25,
    expand: float = 0.04,
    max_images: int = 0,
    ocr_sessions: dict[str, ort.InferenceSession] | None = None,
    manifest_jsonl: Path | None = None,
) -> dict[str, Any]:
    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    images = coco["images"][:max_images] if max_images > 0 else coco["images"]
    img_ids = {im["id"] for im in images}

    gt_by_img: dict[int, list[tuple[float, float, float, float]]] = {im["id"]: [] for im in images}
    for a in coco["annotations"]:
        if a["image_id"] in img_ids:
            x, y, w, h = a["bbox"]
            gt_by_img[a["image_id"]].append((float(x), float(y), float(x + w), float(y + h)))

    meta_by_fname: dict[str, dict[str, Any]] = {}
    if manifest_jsonl and manifest_jsonl.is_file():
        for line in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                meta_by_fname[row["file_name"]] = row

    in_name = det_sess.get_inputs()[0].name
    all_preds_ap: list[tuple[int, float, tuple[float, float, float, float]]] = []

    total_gt = 0
    matched_gt = 0
    total_pred_at_thr = 0
    ious: list[float] = []
    # Margin metrics on matched boxes: positive = covers beyond GT, negative = clips inside GT
    raw_clip_lr = 0
    raw_clip_tb = 0
    exp_clip_lr = 0
    exp_clip_tb = 0
    lr_margins_pct: list[float] = []
    tb_margins_pct: list[float] = []

    by_cat: dict[str, dict[str, int]] = {}
    ocr_stats: dict[str, dict[str, Any]] = {
        k: {"gt_crop_exact": 0, "e2e_exact": 0, "total": 0, "by_cat": {}}
        for k in (ocr_sessions or {})
    }

    for im in images:
        p = img_root / im["file_name"]
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        oh, ow = img.shape[:2]
        lb, scale = letterbox_bgr(img, 640)
        blob = np.transpose(lb.astype(np.float32), (2, 0, 1))[None]
        raw = det_sess.run(None, {in_name: blob})[0]
        preds_low = decode_yolox(raw, scale, ow, oh, conf_thr=0.01, nms_thr=0.65)
        for x1, y1, x2, y2, sc in preds_low:
            all_preds_ap.append((im["id"], sc, (x1, y1, x2, y2)))

        preds = [pr for pr in preds_low if pr[4] >= conf_thr]
        total_pred_at_thr += len(preds)
        gts = gt_by_img[im["id"]]
        total_gt += len(gts)

        meta = meta_by_fname.get(im["file_name"])
        cat = meta["category"] if meta else ("cn_green" if im["file_name"].startswith("g/") else "all")
        cat_bucket = by_cat.setdefault(cat, {"gt": 0, "hit": 0})
        cat_bucket["gt"] += len(gts)

        used = set()
        for gbox in gts:
            best_iou, best_idx = 0.0, -1
            for j, pr in enumerate(preds):
                if j in used:
                    continue
                iou = box_iou_xyxy(pr[:4], gbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, j
            if best_iou >= 0.5 and best_idx >= 0:
                used.add(best_idx)
                matched_gt += 1
                cat_bucket["hit"] += 1
                ious.append(best_iou)
                pbox = preds[best_idx][:4]
                gw = max(1.0, gbox[2] - gbox[0])
                gh = max(1.0, gbox[3] - gbox[1])
                # Negative value means predicted box cuts INSIDE GT plate
                left_m = (gbox[0] - pbox[0]) / gw
                right_m = (pbox[2] - gbox[2]) / gw
                top_m = (gbox[1] - pbox[1]) / gh
                bot_m = (pbox[3] - gbox[3]) / gh
                lr_margins_pct.extend([left_m * 100.0, right_m * 100.0])
                tb_margins_pct.extend([top_m * 100.0, bot_m * 100.0])
                # Clip threshold: > 2% inside GT edge risks slicing first/last char
                if left_m < -0.02 or right_m < -0.02:
                    raw_clip_lr += 1
                if top_m < -0.02 or bot_m < -0.02:
                    raw_clip_tb += 1
                ebox = expand_box(pbox, expand, ow, oh)
                e_left = (gbox[0] - ebox[0]) / gw
                e_right = (ebox[2] - gbox[2]) / gw
                e_top = (gbox[1] - ebox[1]) / gh
                e_bot = (ebox[3] - gbox[3]) / gh
                if e_left < -0.02 or e_right < -0.02:
                    exp_clip_lr += 1
                if e_top < -0.02 or e_bot < -0.02:
                    exp_clip_tb += 1

                if ocr_sessions and meta and "plate" in meta:
                    gt_plate = meta["plate"]
                    for name, osess in ocr_sessions.items():
                        ocr_stats[name]["total"] += 1
                        cb = ocr_stats[name]["by_cat"].setdefault(cat, {"total": 0, "gt_exact": 0, "e2e_exact": 0})
                        cb["total"] += 1
                        gt_txt, _, _ = run_ocr_crop(osess, img, gbox)
                        e2e_txt, _, _ = run_ocr_crop(osess, img, ebox)
                        if gt_txt == gt_plate:
                            ocr_stats[name]["gt_crop_exact"] += 1
                            cb["gt_exact"] += 1
                        if e2e_txt == gt_plate:
                            ocr_stats[name]["e2e_exact"] += 1
                            cb["e2e_exact"] += 1
            elif ocr_sessions and meta and "plate" in meta:
                gt_plate = meta["plate"]
                for name, osess in ocr_sessions.items():
                    ocr_stats[name]["total"] += 1
                    cb = ocr_stats[name]["by_cat"].setdefault(cat, {"total": 0, "gt_exact": 0, "e2e_exact": 0})
                    cb["total"] += 1
                    gt_txt, _, _ = run_ocr_crop(osess, img, gbox)
                    if gt_txt == gt_plate:
                        ocr_stats[name]["gt_crop_exact"] += 1
                        cb["gt_exact"] += 1

    ap50 = compute_ap50(all_preds_ap, gt_by_img)
    recall = matched_gt / total_gt if total_gt else 0.0
    precision = matched_gt / total_pred_at_thr if total_pred_at_thr else 0.0
    res: dict[str, Any] = {
        "images": len(images),
        "gt_boxes": total_gt,
        "matched_gt_iou50": matched_gt,
        "pred_boxes_at_conf": total_pred_at_thr,
        "conf_thr": conf_thr,
        "expand": expand,
        "recall_iou50": round(recall, 4),
        "precision_iou50": round(precision, 4),
        "ap50": round(ap50, 4),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "margin_stats": {
            "matched_count": matched_gt,
            "raw_clip_lr_gt2pct": raw_clip_lr,
            "raw_clip_tb_gt2pct": raw_clip_tb,
            "expanded_clip_lr_gt2pct": exp_clip_lr,
            "expanded_clip_tb_gt2pct": exp_clip_tb,
            "lr_margin_p10_pct": round(float(np.percentile(lr_margins_pct, 10)), 2) if lr_margins_pct else None,
            "lr_margin_p50_pct": round(float(np.percentile(lr_margins_pct, 50)), 2) if lr_margins_pct else None,
            "tb_margin_p10_pct": round(float(np.percentile(tb_margins_pct, 10)), 2) if tb_margins_pct else None,
            "tb_margin_p50_pct": round(float(np.percentile(tb_margins_pct, 50)), 2) if tb_margins_pct else None,
        },
        "by_category": {
            k: {**v, "recall": round(v["hit"] / v["gt"], 4) if v["gt"] else 0.0}
            for k, v in sorted(by_cat.items())
        },
    }
    if ocr_sessions:
        res["ocr"] = ocr_stats
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--det-onnx", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--coco-json", type=Path, required=True)
    ap.add_argument("--manifest-jsonl", type=Path, default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--expand", type=float, default=0.04)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--ocr-xs", type=Path, default=None)
    ap.add_argument("--ocr-s", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    det_sess = ort.InferenceSession(str(args.det_onnx), providers=["CPUExecutionProvider"])
    ocr_sessions: dict[str, ort.InferenceSession] = {}
    if args.ocr_xs:
        ocr_sessions["cct_xs_v2"] = ort.InferenceSession(str(args.ocr_xs), providers=["CPUExecutionProvider"])
    if args.ocr_s:
        ocr_sessions["cct_s_v2"] = ort.InferenceSession(str(args.ocr_s), providers=["CPUExecutionProvider"])

    res = eval_detector_coco(
        det_sess,
        args.img_root,
        args.coco_json,
        conf_thr=args.conf,
        expand=args.expand,
        max_images=args.max_images,
        ocr_sessions=ocr_sessions or None,
        manifest_jsonl=args.manifest_jsonl,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
