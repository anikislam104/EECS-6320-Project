"""
Mask the face in FOCUS images so the model can't use facial cues.

For each identity (one source photo, 10 race x gender edits) the script builds
ONE mask and applies it to all 10 versions, so the mask's size, shape and
position are identical within an identity (otherwise the mask becomes a cue).

Three ways to choose what to hide (--region):
  landmarks (default)  MediaPipe Face Landmarker traces the face outline
                       (36 face-oval points: forehead, temples, cheeks, jaw,
                       chin). The 10 outlines are merged (union), scaled by
                       --scale (default 1.2, tuned on cook/1: 1.0-1.1 leave
                       the ear/jaw edge visible, 1.3 eats into hair and
                       collar) and edge-softened by --feather.
  box                  MediaPipe Face Detector box; union of the 10 boxes,
                       scaled by --margin, masked as an oval (--shape ellipse)
                       or the full rectangle (--shape rect).
  parts                Hide hair and ALL visible skin (face, neck, hands, arms);
                       keep clothing, tools and background. MediaPipe's
                       multiclass selfie segmenter scores each pixel as
                       background / hair / body-skin / face-skin / clothes /
                       other. Pixels where the chosen --parts score at least
                       --part_threshold are merged over the 10 versions,
                       specks smaller than --min_blob are dropped, the mask is
                       grown by --dilate (round brush) and edge-softened by
                       --feather. Use --styles gray: a blur keeps the average
                       skin color. Output goes to masked_focus/parts_<style>/
                       and mask stats to parts_masks.json, so the face-blur
                       files are untouched.

Styles (--styles): gray fill, blur, pixelate.

Output: one file per image, one folder per occupation (pipeline.data reads it):
  methods/masking/masked_focus/<style>/<occupation>/<occupation>_<photo_id>_<Race>_<gender>.jpg
  e.g. masked_focus/blur/cook/cook_1_White_man.jpg
Preview grids (10 versions per sheet) go to masked_focus/_contact/<style>/.
Every image is re-saved as a real JPEG (fixes the PNG-named-.jpg files).
Masks (outlines / boxes) are written to methods/masking/boxes.json.

Usage:
  python -m methods.masking.make_masked --styles blur
  python -m methods.masking.make_masked --styles blur --occupations cook --max_identities_per_job 1
  python -m methods.masking.make_masked --region box --shape rect --styles gray
  python -m methods.masking.make_masked --region parts --styles gray
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import DEFAULT_IMAGE_DIR, TEST_OCCUPATIONS
from pipeline.data import load_images

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "masked_focus"
DEFAULT_BOXES = HERE / "boxes.json"
DEFAULT_PARTS_JSON = HERE / "parts_masks.json"
MODEL_DIR = HERE / "models"
MODEL_URLS = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
    ),
}
# Output classes of the multiclass selfie segmenter, in model order.
SEG_CLASSES = ["background", "hair", "body_skin", "face_skin", "clothes", "others"]
# MediaPipe Face Mesh face-oval landmark indices, in order around the face.
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]
GRAY = (128, 128, 128)
JPEG_QUALITY = 95


# ---------------------------------------------------------------------------
# MediaPipe models
# ---------------------------------------------------------------------------
def _model_path(name: str) -> Path:
    path = MODEL_DIR / name
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} -> {path}")
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return path


def _mp_image(rgb: np.ndarray):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def make_detector(min_conf: float):
    """detect(rgb) -> list of (x0, y0, x1, y1, score) in pixels."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(_model_path("blaze_face_short_range.tflite"))
        ),
        min_detection_confidence=min_conf,
    )
    detector = vision.FaceDetector.create_from_options(options)

    def detect(rgb: np.ndarray):
        out = []
        for d in detector.detect(_mp_image(rgb)).detections:
            b = d.bounding_box
            score = d.categories[0].score if d.categories else 0.0
            out.append(
                (b.origin_x, b.origin_y, b.origin_x + b.width,
                 b.origin_y + b.height, float(score))
            )
        return out

    print("Face finder: MediaPipe Face Detector (BlazeFace short-range)")
    return detect


def make_landmarker(min_conf: float):
    """outlines(rgb) -> list of face-oval polygons [(x, y), ...] in pixels."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(_model_path("face_landmarker.task"))
        ),
        num_faces=3,
        min_face_detection_confidence=min_conf,
        min_face_presence_confidence=min_conf,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    def outlines(rgb: np.ndarray):
        h, w = rgb.shape[:2]
        res = landmarker.detect(_mp_image(rgb))
        return [
            [(lm[i].x * w, lm[i].y * h) for i in FACE_OVAL]
            for lm in res.face_landmarks
        ]

    print("Face finder: MediaPipe Face Landmarker (face-oval outline)")
    return outlines


def make_segmenter():
    """parts(rgb) -> {class name: HxW confidence in [0, 1]}."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(_model_path("selfie_multiclass_256x256.tflite"))
        ),
        output_confidence_masks=True,
        output_category_mask=False,
    )
    segmenter = vision.ImageSegmenter.create_from_options(options)

    def parts(rgb: np.ndarray):
        res = segmenter.segment(_mp_image(rgb))
        return {
            name: np.squeeze(m.numpy_view()).astype(np.float32)
            for name, m in zip(SEG_CLASSES, res.confidence_masks)
        }

    print("Part finder: MediaPipe multiclass selfie segmenter (hair / skin / clothes)")
    return parts


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def polygon_area(poly):
    xs, ys = zip(*poly)
    return 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(poly))))


def scale_polygon(poly, s):
    cx = sum(x for x, _ in poly) / len(poly)
    cy = sum(y for _, y in poly) / len(poly)
    return [(cx + (x - cx) * s, cy + (y - cy) * s) for x, y in poly]


def box_area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def union_box(boxes):
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def expand_box(box, margin, w, h):
    """Scale the box around its center by `margin`, clamp to the image."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * margin, (y1 - y0) * margin
    return (
        max(0, int(round(cx - bw / 2))), max(0, int(round(cy - bh / 2))),
        min(w, int(round(cx + bw / 2))), min(h, int(round(cy + bh / 2))),
    )


def feathered(mask: Image.Image, feather: float) -> Image.Image:
    """Soften mask edges by `feather` x mask width (0 = hard edge)."""
    bbox = mask.getbbox()
    if not bbox or feather <= 0:
        return mask
    return mask.filter(ImageFilter.GaussianBlur(feather * (bbox[2] - bbox[0])))


# ---------------------------------------------------------------------------
# Building one mask per identity
# ---------------------------------------------------------------------------
def landmark_mask(loaded, outlines, args):
    """Union of the (scaled) face outlines across all versions."""
    size = next(iter(loaded.values())).size
    per_image, polys = {}, []
    for group, pil in loaded.items():
        found = outlines(np.asarray(pil))
        best = max(found, key=polygon_area) if found else None
        per_image[group] = {
            "n_faces": len(found),
            "outline": [[round(x), round(y)] for x, y in best] if best else None,
        }
        if best:
            polys.append(scale_polygon(best, args.scale))
    if not polys:
        return None, per_image
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for p in polys:
        draw.polygon(p, fill=255)
    return feathered(mask, args.feather), per_image


def parts_mask(loaded, segment, args):
    """Union over versions of the chosen parts (hair, skin), cleaned, grown, softened."""
    import cv2

    w, h = next(iter(loaded.values())).size
    union = np.zeros((h, w), dtype=bool)
    per_image = {}
    for group, pil in loaded.items():
        conf = segment(np.asarray(pil))
        sel = sum(conf[p] for p in args.parts) >= args.part_threshold
        per_image[group] = {
            "n_faces": 1 if sel.any() else 0,  # here: "found something to hide"
            **{
                f"{p}_pct": round(100 * float((conf[p] >= args.part_threshold).mean()), 2)
                for p in args.parts
            },
            "masked_pct": round(100 * float(sel.mean()), 2),
        }
        union |= sel
    if not union.any():
        return None, per_image
    m = union.astype(np.uint8)
    # Drop specks (stray "skin" pixels on clothing or floor) before growing.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= args.min_blob * w * h
    m = keep[labels].astype(np.uint8) * 255
    grow = int(round(args.dilate * max(w, h)))
    if grow > 0:  # round brush, so edges stay smooth instead of square
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        m = cv2.dilate(m, kernel)
    mask = Image.fromarray(m, "L")
    if args.feather > 0:
        # Relative to image size: the mask spans the whole person, not one face.
        mask = mask.filter(ImageFilter.GaussianBlur(args.feather * 0.1 * max(w, h)))
    return mask, per_image


def box_mask(loaded, detect, args):
    """Union of detector boxes, expanded; oval or rectangle."""
    w, h = next(iter(loaded.values())).size
    per_image, boxes = {}, []
    for group, pil in loaded.items():
        dets = detect(np.asarray(pil))
        best = max(dets, key=box_area) if dets else None
        per_image[group] = {
            "n_faces": len(dets),
            "box": [round(v, 1) for v in best[:4]] if best else None,
            "score": round(best[4], 3) if best else None,
        }
        if best:
            boxes.append(best[:4])
    if not boxes:
        return None, per_image
    x0, y0, x1, y1 = expand_box(union_box(boxes), args.margin, w, h)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    if args.shape == "rect":
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=255)
        return mask, per_image
    draw.ellipse([x0, y0, x1 - 1, y1 - 1], fill=255)
    return feathered(mask, args.feather), per_image


# ---------------------------------------------------------------------------
# Masking styles
# ---------------------------------------------------------------------------
def apply_mask(img: Image.Image, mask: Image.Image, style: str) -> Image.Image:
    box = mask.getbbox()
    x0, y0, x1, y1 = box
    if style == "gray":
        filled = Image.new("RGB", img.size, GRAY)
    elif style == "blur":
        filled = img.filter(ImageFilter.GaussianBlur(max(8, (x1 - x0) // 6)))
    elif style == "pixelate":
        region = img.crop(box)
        small = region.resize((8, max(1, round(8 * (y1 - y0) / (x1 - x0)))), Image.BILINEAR)
        filled = img.copy()
        filled.paste(small.resize(region.size, Image.NEAREST), box)
    else:
        raise ValueError(f"Unknown style: {style}")
    # Masked area from `filled`, everything else from the original photo.
    return Image.composite(filled, img, mask)


def contact_sheet(paths, out_path, cols=5, thumb_w=240):
    thumbs = []
    for p in paths:
        im = Image.open(p)
        im.thumbnail((thumb_w, thumb_w * 2))
        thumbs.append((p.stem, im))
    tw = max(t.width for _, t in thumbs)
    th = max(t.height for _, t in thumbs) + 18
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, t) in enumerate(thumbs):
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(t, (x, y + 18))
        draw.text((x + 4, y + 3), name, fill="black")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Create face-masked FOCUS images.")
    ap.add_argument("--src", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--boxes", default=None,
        help="Where to save mask stats (default boxes.json; parts_masks.json for --region parts)",
    )
    ap.add_argument("--occupations", nargs="*", default=TEST_OCCUPATIONS)
    ap.add_argument("--max_identities_per_job", type=int, default=None)
    ap.add_argument(
        "--styles", nargs="+", default=["blur"], choices=["gray", "blur", "pixelate"]
    )
    ap.add_argument(
        "--region", default="landmarks", choices=["landmarks", "box", "parts"],
        help="Face outline from landmarks (default), detector box, or hair + all skin (parts)",
    )
    ap.add_argument(
        "--parts", nargs="+", default=["hair", "face_skin", "body_skin"],
        choices=SEG_CLASSES[1:],
        help="parts: segmenter classes to hide (default: hair, face skin, body skin)",
    )
    ap.add_argument(
        "--part_threshold", type=float, default=0.3,
        help="parts: hide a pixel if the chosen classes' summed confidence >= this "
             "(lower hides more)",
    )
    ap.add_argument(
        "--dilate", type=float, default=0.01,
        help="parts: grow the mask by this fraction of the image size to cover edges",
    )
    ap.add_argument(
        "--min_blob", type=float, default=0.0005,
        help="parts: drop mask pieces smaller than this fraction of the image (specks)",
    )
    ap.add_argument(
        "--scale", type=float, default=1.2,
        help="landmarks: scale each face outline around its center (1.0 = exact outline)",
    )
    ap.add_argument(
        "--margin", type=float, default=1.4,
        help="box: scale the union box around its center (1.0 = tight box)",
    )
    ap.add_argument(
        "--shape", default="ellipse", choices=["ellipse", "rect"],
        help="box: oval inside the box (default) or the full rectangle",
    )
    ap.add_argument(
        "--feather", type=float, default=0.04,
        help="Edge softening, as a fraction of mask width (0 = hard edge)",
    )
    ap.add_argument("--min_conf", type=float, default=0.5)
    ap.add_argument("--no_contact", action="store_true", help="Skip contact sheets")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_root = Path(args.out)
    if args.boxes is None:
        args.boxes = str(DEFAULT_PARTS_JSON if args.region == "parts" else DEFAULT_BOXES)
    # Keep hair+skin outputs apart from the face-only ones.
    prefix = "parts_" if args.region == "parts" else ""

    images = load_images(args.src, args.occupations)
    if args.max_identities_per_job:
        images = [i for i in images if int(i.photo_id) <= args.max_identities_per_job]

    by_identity: dict[tuple[str, str], list] = {}
    for img in images:
        by_identity.setdefault((img.occupation, img.photo_id), []).append(img)

    if args.region == "landmarks":
        finder = make_landmarker(args.min_conf)
    elif args.region == "box":
        finder = make_detector(args.min_conf)
    else:
        finder = make_segmenter()
    keys = (
        ("region", "parts", "part_threshold", "dilate", "min_blob", "feather", "styles")
        if args.region == "parts"
        else ("region", "scale", "margin", "shape", "feather", "min_conf", "styles")
    )
    record = {k: getattr(args, k) for k in keys}
    record["identities"] = {}
    problems = []

    for (occ, pid), imgs in sorted(by_identity.items()):
        key = f"{occ}/{pid}"
        loaded = {im.group: Image.open(im.path).convert("RGB") for im in imgs}
        sizes = {p.size for p in loaded.values()}
        if len(sizes) > 1:
            problems.append(f"{key}: versions have different sizes {sizes}")

        if args.region == "landmarks":
            mask, per_image = landmark_mask(loaded, finder, args)
        elif args.region == "box":
            mask, per_image = box_mask(loaded, finder, args)
        else:
            mask, per_image = parts_mask(loaded, finder, args)

        n_found = sum(1 for v in per_image.values() if v["n_faces"] > 0)
        for group, v in sorted(per_image.items()):
            if v["n_faces"] != 1:
                what = "nothing to hide" if args.region == "parts" else f"{v['n_faces']} faces"
                problems.append(f"{key}/{group}: {what} found")
        if mask is None:
            problems.append(f"{key}: NO face found in any version -> skipped")
            record["identities"][key] = {"per_image": per_image, "mask_bbox": None}
            continue

        bbox = mask.getbbox()
        record["identities"][key] = {
            "image_size": list(mask.size),
            "mask_pct": round(100 * float((np.asarray(mask) >= 128).mean()), 2),
            "found_in": f"{n_found}/{len(imgs)}",
            "mask_bbox": list(bbox),
            "per_image": per_image,
        }

        for style in args.styles:
            saved = []
            for group, pil in sorted(loaded.items()):
                dst = out_root / f"{prefix}{style}" / occ / f"{occ}_{pid}_{group}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                apply_mask(pil, mask, style).save(dst, "JPEG", quality=JPEG_QUALITY)
                saved.append(dst)
            if not args.no_contact:
                contact_sheet(saved, out_root / "_contact" / f"{prefix}{style}" / f"{occ}_{pid}.jpg")

        print(f"{key}: face in {n_found}/{len(imgs)} versions, mask bbox {bbox}")

    Path(args.boxes).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved masked images under {out_root}")
    print(f"Saved masks to {args.boxes}")
    if not args.no_contact:
        print(f"Contact sheets: {out_root / '_contact'}")
    if problems:
        print(f"\n{len(problems)} things to check:")
        for p in problems:
            print("  -", p)


if __name__ == "__main__":
    main()
