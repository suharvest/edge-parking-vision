#!/usr/bin/env python3
"""Generate controlled North American (white/yellow/light/two-line) validation scenes.

Programmatically draws realistic North American plates (no third-party plate
images or templates; uses system DejaVu/Liberation sans-serif fonts) mounted onto
synthetic car-rear bumper/trunk scenes (1280x720) with exact GT bounding boxes
and GT plate strings (including repeated adjacent characters like ``7AA8822``,
``8XYZ999``, ``G00D111`` to exercise ``slot_argmax`` and ``O/0``, ``I/1`` preservation).

Categories covered:
  - ``us_white``: white-background single-line (e.g. CA, TX, WA, IL)
  - ``us_yellow``: yellow/gold-background single-line (e.g. NY, NJ, PA)
  - ``us_light``: light-colored / gradient-background single-line (e.g. FL, CO, AZ)
  - ``us_twoline``: two-line / stacked plates (7:4 / 3:2 motorcycle & commercial)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
]

WHITE_TEMPLATES = [
    ("CALIFORNIA", (248, 249, 250), (242, 244, 246), (22, 46, 118), (190, 35, 35)),
    ("TEXAS", (250, 250, 250), (244, 244, 244), (18, 20, 24), (25, 45, 110)),
    ("WASHINGTON", (248, 250, 252), (220, 232, 242), (24, 52, 112), (20, 88, 128)),
    ("ILLINOIS", (252, 252, 252), (235, 238, 244), (175, 28, 36), (26, 56, 118)),
]

YELLOW_TEMPLATES = [
    ("NEW YORK", (245, 198, 42), (236, 178, 28), (18, 36, 92), (18, 36, 92)),
    ("NEW JERSEY", (248, 224, 96), (244, 238, 188), (22, 22, 22), (35, 35, 35)),
    ("PENNSYLVANIA", (246, 212, 68), (246, 246, 242), (18, 44, 108), (18, 44, 108)),
]

LIGHT_TEMPLATES = [
    ("FLORIDA", (246, 250, 244), (218, 238, 216), (26, 96, 48), (220, 112, 20)),
    ("COLORADO", (222, 242, 232), (248, 250, 248), (18, 84, 52), (18, 84, 52)),
    ("ARIZONA", (245, 226, 206), (216, 232, 240), (74, 34, 68), (168, 72, 42)),
    ("OREGON", (236, 245, 250), (224, 236, 224), (24, 66, 108), (34, 92, 54)),
]

CURATED_SINGLE_PLATES = [
    "7AA8822", "8XYZ999", "G00D111", "2OO1II9", "ABC1234",
    "KLM5566", "9TRK404", "CA7788P", "TXB0099", "NYE4421",
    "FL8832W", "WA5511K", "CO3300M", "AZ9922R", "IL6644V",
    "NJ1122X", "PA7700Z", "OR4488D", "3B2299C", "6HH0077",
    "M88N99P", "5DD4433", "Q11W22E", "8JJ7766", "V00X11Y",
]

CURATED_TWOLINE_PLATES = [
    ("CA", "1234"), ("77X", "99Y"), ("MC", "8822"), ("TX", "4400"),
    ("NY", "5511"), ("FL", "0099"), ("WA", "7733"), ("OR", "2288"),
    ("AZ", "6644"), ("CO", "3311"), ("IL", "9955"), ("PA", "1177"),
    ("NJ", "8800"), ("OH", "4466"), ("NV", "2211"), ("UT", "7799"),
]


def find_font() -> str:
    for p in DEFAULT_FONT_CANDIDATES:
        if Path(p).is_file():
            return p
    raise FileNotFoundError(f"no sans-serif bold font found in {DEFAULT_FONT_CANDIDATES}")


def _fit_font(font_path: str, text: str, max_w: int, max_h: int) -> ImageFont.FreeTypeFont:
    size = max_h
    while size > 10:
        f = ImageFont.truetype(font_path, size)
        box = f.getbbox(text)
        if (box[2] - box[0]) <= max_w and (box[3] - box[1]) <= max_h:
            return f
        size -= 2
    return ImageFont.truetype(font_path, 10)


def draw_us_plate(
    text: str | tuple[str, str],
    category: str,
    font_path: str,
    rng: random.Random,
) -> tuple[Image.Image, str]:
    """Render a high-res North American plate crop (single-line 2:1 or two-line 1.55:1)."""
    if category == "us_white":
        state, top_c, bot_c, ink_c, hdr_c = rng.choice(WHITE_TEMPLATES)
    elif category == "us_yellow":
        state, top_c, bot_c, ink_c, hdr_c = rng.choice(YELLOW_TEMPLATES)
    elif category == "us_light":
        state, top_c, bot_c, ink_c, hdr_c = rng.choice(LIGHT_TEMPLATES)
    else:
        state, top_c, bot_c, ink_c, hdr_c = rng.choice(WHITE_TEMPLATES + YELLOW_TEMPLATES + LIGHT_TEMPLATES)

    if category == "us_twoline":
        w, h = 360, 232  # ~1.55:1 motorcycle/stacked
    else:
        w, h = 480, 240  # 2:1 standard US 12"x6"

    img = Image.new("RGB", (w, h))
    for y in range(h):
        t = y / max(1, h - 1)
        row_c = tuple(round(a + (b - a) * t) for a, b in zip(top_c, bot_c))
        img.paste(row_c, (0, y, w, y + 1))

    draw = ImageDraw.Draw(img)
    # Subtle outer embossed border and screw dots
    border_c = tuple(max(0, c - 60) for c in top_c)
    draw.rounded_rectangle([4, 4, w - 5, h - 5], radius=14, outline=border_c, width=5)
    for sx, sy in ((28, 22), (w - 28, 22), (28, h - 22), (w - 28, h - 22)):
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(90, 95, 100), outline=(45, 45, 45))

    # Top state header text
    hdr_font = _fit_font(font_path, state, int(w * 0.62), int(h * 0.16))
    hb = hdr_font.getbbox(state)
    hx = (w - (hb[2] - hb[0])) // 2 - hb[0]
    hy = int(h * 0.06) - hb[1]
    draw.text((hx, hy), state, font=hdr_font, fill=hdr_c)

    if category == "us_twoline":
        assert isinstance(text, tuple)
        line1, line2 = text
        f1 = _fit_font(font_path, line1, int(w * 0.72), int(h * 0.30))
        f2 = _fit_font(font_path, line2, int(w * 0.80), int(h * 0.34))
        b1 = f1.getbbox(line1)
        b2 = f2.getbbox(line2)
        draw.text(((w - (b1[2] - b1[0])) // 2 - b1[0], int(h * 0.25) - b1[1]), line1, font=f1, fill=ink_c)
        draw.text(((w - (b2[2] - b2[0])) // 2 - b2[0], int(h * 0.56) - b2[1]), line2, font=f2, fill=ink_c)
        gt = line1 + line2
    else:
        assert isinstance(text, str)
        f_main = _fit_font(font_path, text, int(w * 0.84), int(h * 0.52))
        mb = f_main.getbbox(text)
        mx = (w - (mb[2] - mb[0])) // 2 - mb[0]
        my = int(h * 0.27) + (int(h * 0.54) - (mb[3] - mb[1])) // 2 - mb[1]
        draw.text((mx, my), text, font=f_main, fill=ink_c)
        gt = text

    return img, gt


def compose_car_scene(
    plate_img: Image.Image,
    rng: random.Random,
    *,
    width: int = 1280,
    height: int = 720,
) -> tuple[Image.Image, list[float]]:
    """Paste plate onto a synthetic rear-of-vehicle parking scene and return exact bbox [x,y,w,h]."""
    # Road / parking lot background
    asphalt = rng.randint(55, 110)
    sky = rng.randint(150, 215)
    scene = Image.new("RGB", (width, height), (asphalt, asphalt, asphalt + 4))
    draw = ImageDraw.Draw(scene)
    horizon = rng.randint(int(height * 0.12), int(height * 0.28))
    draw.rectangle([0, 0, width, horizon], fill=(sky, sky + 8, min(255, sky + 18)))

    # Car body colors (dark, silver, white, red, blue, charcoal)
    car_palette = [
        (32, 36, 42), (210, 214, 218), (235, 236, 238), (138, 32, 34),
        (36, 62, 108), (78, 84, 92), (165, 168, 172), (48, 52, 46),
    ]
    car_c = rng.choice(car_palette)
    bumper_c = tuple(max(12, c - 26) for c in car_c)

    # Plate size in scene (realistic gate camera range: 110..240 px wide)
    pw = rng.randint(120, 230)
    ph = max(48, round(pw * plate_img.height / plate_img.width))

    # Car bounding geometry around the plate
    car_w = int(pw * rng.uniform(3.2, 4.4))
    car_h = int(car_w * rng.uniform(0.62, 0.78))
    cx = rng.randint(max(car_w // 2 + 20, int(width * 0.28)), min(width - car_w // 2 - 20, int(width * 0.72)))
    cy = rng.randint(max(car_h // 2 + 20, int(height * 0.42)), min(height - car_h // 2 - 20, int(height * 0.66)))

    x0, y0, x1, y1 = cx - car_w // 2, cy - car_h // 2, cx + car_w // 2, cy + car_h // 2
    # Shadow under car
    draw.ellipse([x0 - 20, y1 - 24, x1 + 20, y1 + 36], fill=(28, 28, 30))
    # Rear body + window + taillights + bumper + plate recess
    draw.rounded_rectangle([x0, y0, x1, y1], radius=34, fill=car_c, outline=(25, 25, 28), width=3)
    draw.rounded_rectangle(
        [x0 + int(car_w * 0.12), y0 + int(car_h * 0.08), x1 - int(car_w * 0.12), y0 + int(car_h * 0.38)],
        radius=16, fill=(36, 42, 48), outline=(20, 20, 24), width=2,
    )
    # Taillights
    tl_y0, tl_y1 = y0 + int(car_h * 0.42), y0 + int(car_h * 0.56)
    draw.rounded_rectangle([x0 + 18, tl_y0, x0 + int(car_w * 0.22), tl_y1], radius=10, fill=(185, 28, 28))
    draw.rounded_rectangle([x1 - int(car_w * 0.22), tl_y0, x1 - 18, tl_y1], radius=10, fill=(185, 28, 28))
    # Bumper
    draw.rounded_rectangle([x0 + 8, y0 + int(car_h * 0.74), x1 - 8, y1 - 6], radius=18, fill=bumper_c)

    # Plate recess (slightly recessed dark frame)
    px = cx - pw // 2 + rng.randint(-12, 12)
    py = y0 + int(car_h * rng.uniform(0.50, 0.64))
    draw.rounded_rectangle([px - 6, py - 6, px + pw + 6, py + ph + 6], radius=6, fill=(24, 24, 26))

    # Resize and paste plate
    p_resized = plate_img.resize((pw, ph), Image.Resampling.LANCZOS)
    scene.paste(p_resized, (px, py))

    # Mild realistic camera blur / sensor noise
    if rng.random() < 0.4:
        scene = scene.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.7)))

    return scene, [float(px), float(py), float(pw), float(ph)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    font_path = find_font()
    rng = random.Random(args.seed)
    img_dir = args.out / "images"
    crop_dir = args.out / "crops"
    img_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    categories = ["us_white", "us_yellow", "us_light", "us_twoline"]
    idx = 0
    for cat in categories:
        for k in range(args.per_category):
            idx += 1
            if cat == "us_twoline":
                text_in: str | tuple[str, str] = CURATED_TWOLINE_PLATES[k % len(CURATED_TWOLINE_PLATES)]
            else:
                text_in = CURATED_SINGLE_PLATES[(idx - 1) % len(CURATED_SINGLE_PLATES)]
            plate_img, gt_text = draw_us_plate(text_in, cat, font_path, rng)
            scene, bbox = compose_car_scene(plate_img, rng)

            fname = f"{idx:04d}_{cat}_{gt_text}.jpg"
            scene_path = img_dir / fname
            crop_path = crop_dir / fname
            scene.save(scene_path, format="JPEG", quality=92)
            plate_img.save(crop_path, format="JPEG", quality=95)

            coco_images.append({"id": idx, "file_name": fname, "width": scene.width, "height": scene.height})
            coco_anns.append({
                "id": idx,
                "image_id": idx,
                "category_id": 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            })
            meta_rows.append({
                "id": idx,
                "file_name": fname,
                "category": cat,
                "plate": gt_text,
                "bbox": bbox,
            })

    (args.out / "instances_us_val.json").write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_anns,
                "categories": [{"id": 1, "name": "plate", "supercategory": "none"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in meta_rows),
        encoding="utf-8",
    )
    print(f"generated {len(meta_rows)} North America validation scenes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
