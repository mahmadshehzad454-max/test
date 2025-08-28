#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np

try:
    import cv2  # type: ignore
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False


def detect_face_bbox_opencv(image: Image.Image):
    if not OPENCV_AVAILABLE:
        return None
    cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, flags=cv2.CASCADE_SCALE_IMAGE, minSize=(60, 60))
    if len(faces) == 0:
        return None
    # pick the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (int(x), int(y), int(x + w), int(y + h))


def compute_passport_crop_box(img_w: int, img_h: int, face_box=None):
    # Desired aspect ratio 3:4 (width:height)
    target_w, target_h = 3, 4
    target_aspect = target_w / target_h

    # Center preferences: center on face if available; aim to keep some headroom
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        face_cx = (fx1 + fx2) / 2
        face_cy = (fy1 + fy2) / 2
        face_h = (fy2 - fy1)
        # Place the face a bit above vertical center (top headroom)
        desired_cy = max(min(face_cy - 0.1 * face_h, img_h * 0.6), img_h * 0.35)
        cx, cy = face_cx, desired_cy
    else:
        cx, cy = img_w / 2, img_h / 2

    # Choose the largest crop with 3:4 aspect that fits inside the image
    if img_w / img_h >= target_aspect:
        crop_h = img_h
        crop_w = int(round(crop_h * target_aspect))
    else:
        crop_w = img_w
        crop_h = int(round(crop_w / target_aspect))

    half_w = crop_w // 2
    half_h = crop_h // 2
    left = int(round(cx - half_w))
    top = int(round(cy - half_h))
    right = left + crop_w
    bottom = top + crop_h

    # Clamp to image bounds
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > img_w:
        shift = right - img_w
        left -= shift
        right = img_w
    if bottom > img_h:
        shift = bottom - img_h
        top -= shift
        bottom = img_h

    left = max(0, left)
    top = max(0, top)
    right = min(img_w, right)
    bottom = min(img_h, bottom)

    return (left, top, right, bottom)


def process_image(input_path: Path, output_dir: Path, export_600x800: bool = True):
    image = Image.open(input_path).convert("RGB")

    face_box = detect_face_bbox_opencv(image)
    crop_box = compute_passport_crop_box(image.width, image.height, face_box)
    cropped = image.crop(crop_box)

    # Ensure correct orientation and slight center crop if aspect is off due to rounding
    cropped = ImageOps.exif_transpose(cropped)

    # Save maximum resolution 3:4 crop
    stem = input_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    max_out = output_dir / f"{stem}_passport_max.jpg"
    cropped.save(max_out, format="JPEG", quality=95, subsampling=1, optimize=True)

    result = {"max": str(max_out)}

    if export_600x800:
        std = cropped.resize((600, 800), Image.LANCZOS)
        std_out = output_dir / f"{stem}_passport_600x800.jpg"
        std.save(std_out, format="JPEG", quality=95, subsampling=1, optimize=True)
        result["600x800"] = str(std_out)

    return result


def main():
    parser = argparse.ArgumentParser(description="Create passport-style 3:4 portrait crops at maximum size.")
    parser.add_argument("input", type=str, help="Path to the source image")
    parser.add_argument("--out", type=str, default="output", help="Output directory")
    parser.add_argument("--no-600x800", action="store_true", help="Do not export 600x800 version")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    outputs = process_image(input_path, Path(args.out), export_600x800=not args.no_600x800)
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

