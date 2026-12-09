"""Download PKU-Market-PCB (COCO) and convert to compact YOLO tiles."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

# COCO category_id is 1-based in the same order as CLASSES.
COCO_ID_TO_YOLO = {i + 1: i for i in range(len(CLASSES))}

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
YOLO_ROOT = DATA_ROOT / "yolo"
RAW_DIR = DATA_ROOT / "raw"


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _crop_around_box(
    img: Image.Image,
    box: tuple[float, float, float, float],
    pad_ratio: float = 2.4,
    min_size: int = 256,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Crop a square patch around a defect so tiny PCB faults fill the frame."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * pad_ratio
    side = max(side, float(min_size))
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    right = int(round(cx + side / 2))
    bottom = int(round(cy + side / 2))

    iw, ih = img.size
    # Shift crop back onto the image instead of shrinking (keeps the box inside).
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > iw:
        left -= right - iw
        right = iw
    if bottom > ih:
        top -= bottom - ih
        bottom = ih
    left = max(0, left)
    top = max(0, top)

    crop = img.crop((left, top, right, bottom))
    nx = x - left
    ny = y - top
    return crop, (nx, ny, w, h)


def _write_yolo_label(path: Path, cls: int, box: tuple[float, float, float, float], size: tuple[int, int]) -> None:
    x, y, w, h = box
    iw, ih = size
    if iw <= 0 or ih <= 0:
        return
    cx = _clip((x + w / 2) / iw, 0.0, 1.0)
    cy = _clip((y + h / 2) / ih, 0.0, 1.0)
    nw = _clip(w / iw, 1e-4, 1.0)
    nh = _clip(h / ih, 1e-4, 1.0)
    path.write_text(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")


def _convert_split(raw: Path, split: str, out_split: str, max_images: int | None) -> int:
    ann_path = raw / "annotations" / f"instances_{split}.json"
    img_dir = raw / split
    with ann_path.open(encoding="utf-8") as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = sorted(by_image.keys())
    rng = random.Random(42)
    rng.shuffle(image_ids)
    if max_images is not None:
        image_ids = image_ids[:max_images]

    img_out = YOLO_ROOT / "images" / out_split
    lbl_out = YOLO_ROOT / "labels" / out_split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    written = 0
    for image_id in image_ids:
        info = images[image_id]
        src = img_dir / info["file_name"]
        if not src.exists():
            continue
        img = Image.open(src).convert("RGB")
        for i, ann in enumerate(by_image[image_id]):
            cls = COCO_ID_TO_YOLO.get(int(ann["category_id"]))
            if cls is None:
                continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w < 2 or h < 2:
                continue
            crop, local = _crop_around_box(img, (x, y, w, h))
            stem = f"{src.stem}_{i:02d}"
            dest_img = img_out / f"{stem}.jpg"
            dest_lbl = lbl_out / f"{stem}.txt"
            crop.save(dest_img, quality=90)
            _write_yolo_label(dest_lbl, cls, local, crop.size)
            written += 1
    return written


def write_yaml() -> Path:
    yaml_path = DATA_ROOT / "pcb.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {YOLO_ROOT.as_posix()}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(CLASSES)}",
                "names:",
                *[f"  {i}: {name}" for i, name in enumerate(CLASSES)],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def prepare(max_train: int = 120, max_val: int = 30) -> Path:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if YOLO_ROOT.exists():
        shutil.rmtree(YOLO_ROOT)

    print("Downloading PKU-Market-PCB (COCO) from Hugging Face...")
    raw = Path(
        snapshot_download(
            "Yeongkwon/pcb-defect-coco",
            repo_type="dataset",
            local_dir=str(RAW_DIR),
        )
    )
    n_train = _convert_split(raw, "train", "train", max_train)
    n_val = _convert_split(raw, "val", "val", max_val)
    yaml_path = write_yaml()
    print(f"Prepared {n_train} train tiles and {n_val} val tiles -> {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    prepare()
