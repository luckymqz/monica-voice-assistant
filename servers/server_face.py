"""
Face Detection Server - YOLO API
=================================
Person/Face detection API server.

Usage:
    python server_face.py --port 8003 --model yolov8n.pt --device cpu
"""

import argparse
import base64
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = str(BASE_DIR / "yolov8n.pt")

app = Flask(__name__)
model = None
model_name = None


def load_model(model_path: str, device: str = "cpu"):
    global model, model_name
    print(f"🔄 Loading YOLO model: {model_path}...")
    model = YOLO(model_path)

    target_device = device

    # Proactively fall back to CPU if CUDA is unavailable or unsupported by this build
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("⚠️ CUDA not available; falling back to CPU for face detection")
            target_device = "cpu"
        else:
            major, _minor = torch.cuda.get_device_capability()
            # Current PyTorch build supports up to sm_90; newer arch (e.g., sm_120) will fail
            if major >= 10:
                print("⚠️ GPU architecture not supported by current PyTorch build; using CPU instead")
                target_device = "cpu"

    try:
        model.to(target_device)
    except Exception as e:
        # Fallback to CPU if CUDA build/arch is not compatible
        print(f"⚠️ Failed to load model on {target_device}: {e}")
        print("🔁 Falling back to CPU for face detection")
        target_device = "cpu"
        model.to(target_device)

    model_name = f"{model_path} [{target_device}]"
    print(f"✅ YOLO model loaded on {target_device}")


@app.route("/detect", methods=["POST"])
def detect():
    try:
        data = request.json
        image_b64 = data.get("image", "")
        threshold = data.get("threshold", 0.5)

        if not image_b64:
            return jsonify({"error": "No image provided"}), 400

        # Decode image
        image_bytes = base64.b64decode(image_b64)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Detect
        results = model(frame, conf=threshold, verbose=False)

        detections = []
        if results and len(results) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls)
                cls_name = results[0].names[cls_id]
                conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                detections.append({
                    "class": cls_name,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2]
                })

        person_count = sum(1 for d in detections if d["class"] == "person")
        print(f"👤 Detected {person_count} person(s)")

        return jsonify({
            "detections": detections,
            "person_detected": person_count > 0,
            "count": person_count
        })

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": model_name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Detection Server")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    load_model(args.model, args.device)

    print(f"🚀 Face Detection Server running on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
