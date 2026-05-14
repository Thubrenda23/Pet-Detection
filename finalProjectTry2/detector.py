"""
Pet detection using your trained YOLO weights only (no default/pretrained swap).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from ultralytics import YOLO

# Your model file — only this file is used. Ultralytics requires a path that ends in `.pt`
# exactly, so `weights.pt copy` is copied to a temporary `.pt` file before loading (same bytes).
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.pt copy"

_pt_loader_path: Path | None = None


def load_model() -> YOLO:
    global _pt_loader_path
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Missing weights file: {WEIGHTS_PATH}")

    # YOLO() rejects paths like "weights.pt copy" (suffix must be .pt only).
    if WEIGHTS_PATH.suffix.lower() == ".pt" and " " not in WEIGHTS_PATH.name:
        return YOLO(str(WEIGHTS_PATH))

    fd, tmp = tempfile.mkstemp(suffix=".pt", prefix="pet_weights_")
    try:
        import os

        os.close(fd)
        _pt_loader_path = Path(tmp)
        shutil.copy2(WEIGHTS_PATH, _pt_loader_path)
        return YOLO(str(_pt_loader_path))
    except Exception:
        try:
            import os

            os.unlink(tmp)
        except OSError:
            pass
        raise


def _class_name(model: YOLO, cls_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return str(names.get(int(cls_id), f"class_{cls_id}"))
    if isinstance(names, (list, tuple)) and 0 <= int(cls_id) < len(names):
        return str(names[int(cls_id)])
    return f"class_{cls_id}"


# If your checkpoint stores generic names like "0" / "1", map class IDs to pet labels.
# Class 0 → first entry, class 1 → second entry. Swap the strings if your training order is reversed.
CLASS_ID_TO_PET = ("cat", "dog")


def _label_and_bucket(model: YOLO, cls_id: int) -> tuple[str, str | None]:
    """Box label text and bucket for counting: 'cat', 'dog', or None if unknown."""
    name = _class_name(model, cls_id)
    low = name.lower()
    if "cat" in low:
        return name, "cat"
    if "dog" in low:
        return name, "dog"
    cid = int(cls_id)
    if 0 <= cid < len(CLASS_ID_TO_PET):
        lab = CLASS_ID_TO_PET[cid]
        return lab, lab
    return name, None


def annotate_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
    *,
    draw_overlay: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Run inference and draw boxes, labels, and optional summary overlay.

    Returns (annotated_bgr, stats) where stats has cat_count, dog_count, conf_used.
    If draw_overlay is False, only boxes and per-detection labels are drawn (cleaner for a web UI).
    """
    results = model.predict(
        source=frame_bgr,
        conf=float(conf),
        verbose=False,
        stream=False,
        task="detect",
    )
    r0 = results[0]
    out = frame_bgr.copy()
    cat_count = dog_count = 0

    if r0.boxes is None or len(r0.boxes) == 0:
        if draw_overlay:
            _draw_summary_overlay(out, cat_count, dog_count, conf)
        return out, {"cat_count": 0, "dog_count": 0, "conf": float(conf)}

    xyxy = r0.boxes.xyxy.cpu().numpy()
    cls = r0.boxes.cls.cpu().numpy().astype(int)
    scores = r0.boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), c, score in zip(xyxy, cls, scores):
        disp, bucket = _label_and_bucket(model, c)
        if bucket == "cat":
            cat_count += 1
            color = (0, 140, 255)
        elif bucket == "dog":
            dog_count += 1
            color = (200, 90, 0)
        else:
            color = (0, 200, 0)

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{disp} {float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, ty1), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if draw_overlay:
        _draw_summary_overlay(out, cat_count, dog_count, conf)
    return out, {"cat_count": cat_count, "dog_count": dog_count, "conf": float(conf)}


def _draw_summary_overlay(
    img: np.ndarray,
    cat_count: int,
    dog_count: int,
    conf: float,
) -> None:
    lines = [
        f"Threshold (conf): {conf:.2f}",
        f"Cats: {cat_count}   Dogs: {dog_count}   Total: {cat_count + dog_count}",
    ]
    y0 = 28
    for i, line in enumerate(lines):
        y = y0 + i * 26
        cv2.putText(
            img,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )


def process_image_file(model: YOLO, path: str, conf: float, out_path: str) -> dict:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    annotated, stats = annotate_frame(model, img, conf)
    cv2.imwrite(out_path, annotated)
    return stats


def process_video_file(
    model: YOLO,
    path: str,
    conf: float,
    out_path: str,
    max_frames: int | None = None,
) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    total_cats = total_dogs = 0
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, stats = annotate_frame(model, frame, conf)
            writer.write(annotated)
            total_cats += stats["cat_count"]
            total_dogs += stats["dog_count"]
            n += 1
            if max_frames is not None and n >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    return {
        "frames_written": n,
        "sum_cat_detections_per_frame": total_cats,
        "sum_dog_detections_per_frame": total_dogs,
        "conf": float(conf),
    }
