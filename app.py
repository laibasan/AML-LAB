"""Starry Night PCB defect inspection UI."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
UPLOADS = ROOT / "static" / "uploads"
RESULTS = ROOT / "static" / "results"
SAMPLES = ROOT / "data" / "yolo" / "images" / "val"

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
COLORS = {
    "missing_hole": (255, 214, 90),
    "mouse_bite": (255, 138, 91),
    "open_circuit": (126, 214, 255),
    "short": (255, 92, 122),
    "spur": (190, 160, 255),
    "spurious_copper": (255, 209, 102),
}

app = Flask(__name__, static_folder="static", template_folder="templates")
_model = None
_model_lock = threading.Lock()


def weights_path() -> Path:
    return MODELS / "pcb_yolo.pt"


def load_model() -> YOLO:
    global _model
    with _model_lock:
        if _model is None:
            path = weights_path()
            if not path.exists():
                raise FileNotFoundError("Trained weights not found. Run train.py first.")
            _model = YOLO(str(path))
        return _model


def load_metrics() -> dict:
    path = MODELS / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def annotate(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        color = COLORS.get(det["name"], (255, 214, 90))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{det['name']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 4, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (18, 24, 48),
            1,
            cv2.LINE_AA,
        )
    return out


def run_detect(image_bgr: np.ndarray, conf: float) -> tuple[np.ndarray, list[dict]]:
    model = load_model()
    pred = model.predict(image_bgr, conf=conf, imgsz=320, device="cpu", verbose=False)[0]
    detections = []
    if pred.boxes is not None:
        for box in pred.boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            name = CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id)
            detections.append(
                {
                    "name": name,
                    "confidence": float(box.conf[0]),
                    "box": [round(v, 1) for v in xyxy],
                }
            )
    annotated = annotate(image_bgr, detections)
    return annotated, detections


@app.route("/")
def index():
    samples = []
    if SAMPLES.exists():
        for p in sorted(SAMPLES.glob("*.jpg"))[:8]:
            samples.append(p.name)
    return render_template(
        "index.html",
        samples=samples,
        metrics=load_metrics(),
        ready=weights_path().exists(),
    )


@app.route("/api/status")
def status():
    return jsonify({"ready": weights_path().exists(), "metrics": load_metrics()})


@app.route("/api/detect", methods=["POST"])
def detect():
    conf = float(request.form.get("confidence", 0.25))
    sample_name = request.form.get("sample")
    if sample_name:
        src = SAMPLES / Path(sample_name).name
        if not src.exists():
            return jsonify({"error": "Sample not found"}), 404
        data = src.read_bytes()
        filename = src.name
    elif "image" in request.files and request.files["image"].filename:
        file = request.files["image"]
        data = file.read()
        filename = file.filename or "upload.jpg"
    else:
        return jsonify({"error": "Upload a PCB image or choose a sample."}), 400

    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "Could not read image."}), 400

    UPLOADS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:10]
    stem = f"{uid}_{Path(filename).stem}"
    in_path = UPLOADS / f"{stem}.jpg"
    out_path = RESULTS / f"{stem}.jpg"
    cv2.imwrite(str(in_path), image)
    annotated, detections = run_detect(image, conf)
    cv2.imwrite(str(out_path), annotated)
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["name"]] = counts.get(d["name"], 0) + 1
    return jsonify(
        {
            "detections": detections,
            "counts": counts,
            "original": url_for("static", filename=f"uploads/{in_path.name}"),
            "annotated": url_for("static", filename=f"results/{out_path.name}"),
        }
    )


@app.route("/samples/<path:name>")
def sample_file(name: str):
    return send_from_directory(SAMPLES, Path(name).name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
