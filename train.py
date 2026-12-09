"""Fast PCB-YOLO-style training: YOLOv8n + transfer learning on defect tiles."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from prepare_data import CLASSES, prepare

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
EXPORT = ROOT / "models"


def train() -> Path:
    yaml_path = prepare(max_train=48, max_val=12)
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=8,
        imgsz=256,
        batch=2,
        device="cpu",
        workers=0,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        freeze=10,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=8.0,
        translate=0.05,
        scale=0.25,
        fliplr=0.5,
        close_mosaic=0,
        patience=4,
        amp=False,
        cache=False,
        plots=True,
        exist_ok=True,
        project=str(RUNS),
        name="pcb_yolo_fast",
        pretrained=True,
        verbose=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    EXPORT.mkdir(parents=True, exist_ok=True)
    dest = EXPORT / "pcb_yolo.pt"
    shutil.copy2(best, dest)

    metrics = {
        "classes": CLASSES,
        "map50": float(getattr(results, "results_dict", {}).get("metrics/mAP50(B)", 0.0) or 0.0),
        "precision": float(getattr(results, "results_dict", {}).get("metrics/precision(B)", 0.0) or 0.0),
        "recall": float(getattr(results, "results_dict", {}).get("metrics/recall(B)", 0.0) or 0.0),
        "save_dir": str(results.save_dir),
        "weights": str(dest),
        "notes": (
            "YOLOv8n COCO-pretrained, frozen backbone (10 layers), 320px tiles, "
            "12 epochs, CPU AdamW. Same 6 PKU-Market-PCB classes as PCB-YOLO."
        ),
    }
    (EXPORT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return dest


if __name__ == "__main__":
    train()
