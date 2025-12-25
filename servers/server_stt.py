"""
STT Server - Whisper Speech-to-Text API
========================================
OpenAI-compatible Whisper API server.

Usage:
    python server_stt.py --port 8001 --model small --device cpu
"""

import argparse
import io

import torch
from flask import Flask, request, jsonify
from faster_whisper import WhisperModel

app = Flask(__name__)
model = None
model_name = None


def load_model(model_path: str, device: str = "cpu"):
    global model, model_name
    print(f"🔄 Loading Whisper model: {model_path}...")
    target_device = device

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("⚠️ CUDA not available; falling back to CPU for STT")
            target_device = "cpu"
        else:
            major, _minor = torch.cuda.get_device_capability()
            # Current PyTorch build supports up to sm_90; newer arch will fail
            if major >= 10:
                print("⚠️ GPU architecture not supported by current build; using CPU instead")
                target_device = "cpu"

    compute_type = "int8" if target_device == "cpu" else "float16"

    try:
        model = WhisperModel(model_path, device=target_device, compute_type=compute_type)
        print(f"✅ Whisper model loaded on {target_device}")
    except Exception as e:
        print(f"⚠️ Failed to load Whisper on {target_device}: {e}")
        print("🔁 Falling back to CPU for STT")
        model = WhisperModel(model_path, device="cpu", compute_type="int8")
        target_device = "cpu"
        print("✅ Whisper model loaded on cpu")

    model_name = f"{model_path} [{target_device}]"


@app.route("/v1/audio/transcriptions", methods=["POST"])
def transcribe():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        audio_file = request.files["file"]
        language = request.form.get("language", "zh")

        audio_bytes = audio_file.read()

        segments, _ = model.transcribe(
            io.BytesIO(audio_bytes),
            language=language,
            vad_filter=True,
        )

        text = "".join(segment.text for segment in segments).strip()
        print(f"📝 Transcribed: {text[:50]}...")
        return jsonify({"text": text})

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": model_name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whisper STT Server")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", type=str, default="small")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    load_model(args.model, args.device)

    print(f"🚀 STT Server running on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
