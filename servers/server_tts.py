"""
TTS Server - Text-to-Speech API
================================
OpenAI-compatible TTS API server.

Usage:
    python server_tts.py --port 8002 --device cpu
"""

import argparse
import io

import numpy as np
import soundfile as sf
from flask import Flask, request, Response, jsonify

# Patch torch.load for TTS compatibility
import torch
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from TTS.api import TTS

app = Flask(__name__)
tts_model = None
model_name = None


def load_model(model_path: str, device: str = "cpu"):
    global tts_model, model_name
    print(f"🔄 Loading TTS model: {model_path}...")
    target_device = device

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("⚠️ CUDA not available; falling back to CPU for TTS")
            target_device = "cpu"
        else:
            major, _minor = torch.cuda.get_device_capability()
            # Current PyTorch build supports up to sm_90; newer arch will fail
            if major >= 10:
                print("⚠️ GPU architecture not supported by current build; using CPU instead")
                target_device = "cpu"

    tts_model = TTS(model_name=model_path, progress_bar=True)

    try:
        tts_model = tts_model.to(target_device)
        print(f"✅ TTS model loaded on {target_device}")
    except Exception as e:
        print(f"⚠️ Failed to load TTS on {target_device}: {e}")
        print("🔁 Falling back to CPU for TTS")
        tts_model = tts_model.to("cpu")
        target_device = "cpu"
        print("✅ TTS model loaded on cpu")

    model_name = f"{model_path} [{target_device}]"


@app.route("/v1/audio/speech", methods=["POST"])
def synthesize():
    try:
        data = request.json
        text = data.get("input", "")
        voice = data.get("voice", "Claribel Deus")

        if not text:
            return jsonify({"error": "No input text"}), 400

        print(f"🎵 Synthesizing: {text[:50]}...")

        # Synthesize
        wav = tts_model.tts(text=text, speaker=voice, language="zh")
        wav_array = np.array(wav, dtype=np.float32)

        # Convert to WAV bytes
        buffer = io.BytesIO()
        sample_rate = getattr(tts_model.synthesizer, "output_sample_rate", 24000)
        sf.write(buffer, wav_array, sample_rate, format="WAV")
        buffer.seek(0)

        print(f"✅ Synthesized {len(wav_array)} samples")
        return Response(buffer.read(), mimetype="audio/wav")

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/v1/voices", methods=["GET"])
def list_voices():
    """List available voices."""
    try:
        speakers = list(tts_model.speakers) if hasattr(tts_model, "speakers") else []
        return jsonify({"voices": speakers})
    except Exception:
        return jsonify({"voices": []})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": model_name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TTS Server")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--model", type=str, default="tts_models/multilingual/multi-dataset/xtts_v2")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    load_model(args.model, args.device)

    print(f"🚀 TTS Server running on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
