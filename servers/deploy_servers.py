"""
Multi-Model Deployment Server
=============================
Deploys STT (Whisper), TTS, LLM, and Face Detection models
as separate API servers running in different processes.

All APIs are OpenAI-compatible where applicable.

Usage:
    python deploy_servers.py --all              # Start all servers
    python deploy_servers.py --stt --llm        # Start specific servers
    python deploy_servers.py --list             # List available servers
"""

import argparse
import multiprocessing
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Callable

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_YOLO = str(BASE_DIR / "yolov8n.pt")

# Server configurations
SERVER_CONFIGS = {
    "stt": {
        "name": "STT (Whisper)",
        "port": 8001,
        "model": "small",  # tiny, base, small, medium, large-v3
        "device": "cpu",   # cpu or cuda
    },
    "tts": {
        "name": "TTS (XTTS)",
        "port": 8002,
        "model": "tts_models/multilingual/multi-dataset/xtts_v2",
        "device": "cpu",
    },
    "llm": {
        "name": "LLM (Qwen)",
        "port": 8000,
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "device": "cpu",
    },
    "face": {
        "name": "Face Detection (YOLO)",
        "port": 8003,
        "model": DEFAULT_YOLO,
        "device": "cpu",
    },
}


def run_stt_server(config: dict):
    """Run Whisper STT server using faster-whisper."""
    import io
    import wave
    from flask import Flask, request, jsonify
    from faster_whisper import WhisperModel

    app = Flask(__name__)

    print(f"🔄 Loading Whisper model: {config['model']}...")
    model = WhisperModel(
        config["model"],
        device=config["device"],
        compute_type="int8" if config["device"] == "cpu" else "float16"
    )
    print(f"✅ Whisper model loaded on {config['device']}")

    @app.route("/v1/audio/transcriptions", methods=["POST"])
    def transcribe():
        try:
            if "file" not in request.files:
                return jsonify({"error": "No file provided"}), 400

            audio_file = request.files["file"]
            language = request.form.get("language", "zh")

            # Read audio data
            audio_bytes = audio_file.read()

            # Transcribe
            segments, _ = model.transcribe(
                io.BytesIO(audio_bytes),
                language=language,
                vad_filter=True,
            )

            text = "".join(segment.text for segment in segments).strip()
            return jsonify({"text": text})

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "model": config["model"]})

    print(f"🚀 STT server starting on port {config['port']}...")
    app.run(host="0.0.0.0", port=config["port"], threaded=True)


def run_tts_server(config: dict):
    """Run TTS server using Coqui TTS."""
    import io
    import numpy as np
    import soundfile as sf
    from flask import Flask, request, Response, jsonify

    app = Flask(__name__)

    print(f"🔄 Loading TTS model: {config['model']}...")

    # Import TTS with torch patch for compatibility
    import torch
    _original_load = torch.load
    def _patched_load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _original_load(*args, **kwargs)
    torch.load = _patched_load

    from TTS.api import TTS
    tts_model = TTS(model_name=config["model"], progress_bar=True)
    if config["device"] == "cuda":
        tts_model = tts_model.to("cuda")
    print(f"✅ TTS model loaded on {config['device']}")

    @app.route("/v1/audio/speech", methods=["POST"])
    def synthesize():
        try:
            data = request.json
            text = data.get("input", "")
            voice = data.get("voice", "Claribel Deus")
            response_format = data.get("response_format", "wav")

            if not text:
                return jsonify({"error": "No input text"}), 400

            # Synthesize
            wav = tts_model.tts(text=text, speaker=voice, language="zh")
            wav_array = np.array(wav, dtype=np.float32)

            # Convert to WAV bytes
            buffer = io.BytesIO()
            sample_rate = getattr(tts_model.synthesizer, 'output_sample_rate', 24000)
            sf.write(buffer, wav_array, sample_rate, format="WAV")
            buffer.seek(0)

            return Response(buffer.read(), mimetype="audio/wav")

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "model": config["model"]})

    print(f"🚀 TTS server starting on port {config['port']}...")
    app.run(host="0.0.0.0", port=config["port"], threaded=True)


def run_llm_server(config: dict):
    """Run LLM server using vLLM or transformers."""
    try:
        # Try vLLM first (faster)
        from vllm import LLM, SamplingParams
        from vllm.entrypoints.openai.api_server import run_server

        print(f"🚀 Starting vLLM server for {config['model']} on port {config['port']}...")
        import subprocess
        subprocess.run([
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", config["model"],
            "--port", str(config["port"]),
            "--host", "0.0.0.0",
        ])
    except ImportError:
        # Fallback to transformers with Flask
        print("⚠️ vLLM not available, using transformers backend...")

        from flask import Flask, request, jsonify
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        app = Flask(__name__)

        print(f"🔄 Loading LLM: {config['model']}...")
        tokenizer = AutoTokenizer.from_pretrained(config["model"], trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            config["model"],
            torch_dtype=torch.float16 if config["device"] == "cuda" else torch.float32,
            device_map=config["device"],
            trust_remote_code=True,
        )
        print(f"✅ LLM loaded on {config['device']}")

        @app.route("/v1/chat/completions", methods=["POST"])
        def chat_completions():
            try:
                data = request.json
                messages = data.get("messages", [])
                max_tokens = data.get("max_tokens", 512)
                temperature = data.get("temperature", 0.7)

                # Format messages
                prompt = ""
                for msg in messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    prompt += f"{role}: {content}\n"
                prompt += "assistant: "

                # Generate
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=tokenizer.eos_token_id,
                )
                response_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

                return jsonify({
                    "choices": [{
                        "message": {"role": "assistant", "content": response_text.strip()},
                        "finish_reason": "stop"
                    }]
                })

            except Exception as e:
                return jsonify({"error": str(e)}), 500

        @app.route("/health", methods=["GET"])
        def health():
            return jsonify({"status": "ok", "model": config["model"]})

        print(f"🚀 LLM server starting on port {config['port']}...")
        app.run(host="0.0.0.0", port=config["port"], threaded=True)


def run_face_detection_server(config: dict):
    """Run face/person detection server using YOLO."""
    import base64
    import cv2
    import numpy as np
    from flask import Flask, request, jsonify
    from ultralytics import YOLO

    app = Flask(__name__)

    print(f"🔄 Loading YOLO model: {config['model']}...")
    model = YOLO(config["model"])
    model.to(config["device"])
    print(f"✅ YOLO model loaded on {config['device']}")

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

            return jsonify({
                "detections": detections,
                "person_detected": person_count > 0,
                "count": person_count
            })

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "model": config["model"]})

    print(f"🚀 Face detection server starting on port {config['port']}...")
    app.run(host="0.0.0.0", port=config["port"], threaded=True)


# Server function mapping
SERVER_FUNCTIONS: Dict[str, Callable] = {
    "stt": run_stt_server,
    "tts": run_tts_server,
    "llm": run_llm_server,
    "face": run_face_detection_server,
}


class ServerManager:
    def __init__(self):
        self.processes: Dict[str, multiprocessing.Process] = {}
        self.running = True

    def start_server(self, server_id: str) -> bool:
        """Start a single server in a new process."""
        if server_id not in SERVER_CONFIGS:
            print(f"❌ Unknown server: {server_id}")
            return False

        if server_id in self.processes and self.processes[server_id].is_alive():
            print(f"⚠️ Server {server_id} is already running")
            return False

        config = SERVER_CONFIGS[server_id]
        func = SERVER_FUNCTIONS[server_id]

        print(f"🔧 Starting {config['name']} server on port {config['port']}...")

        process = multiprocessing.Process(
            target=func,
            args=(config,),
            daemon=True,
            name=f"server-{server_id}"
        )
        process.start()
        self.processes[server_id] = process

        return True

    def start_servers(self, server_ids: List[str]):
        """Start multiple servers."""
        for server_id in server_ids:
            self.start_server(server_id)
            time.sleep(1)  # Stagger startup

    def stop_server(self, server_id: str):
        """Stop a single server."""
        if server_id in self.processes:
            process = self.processes[server_id]
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
            del self.processes[server_id]
            print(f"🛑 Stopped {server_id} server")

    def stop_all(self):
        """Stop all servers."""
        print("\n🛑 Stopping all servers...")
        for server_id in list(self.processes.keys()):
            self.stop_server(server_id)
        self.running = False

    def wait(self):
        """Wait for all servers and handle shutdown."""
        def signal_handler(sig, frame):
            self.stop_all()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        print("\n" + "=" * 50)
        print("✅ All servers started!")
        print("=" * 50)
        print("\nServer Status:")
        for server_id, config in SERVER_CONFIGS.items():
            if server_id in self.processes:
                status = "🟢 Running" if self.processes[server_id].is_alive() else "🔴 Stopped"
                print(f"  {config['name']}: {status} (port {config['port']})")
        print("\nPress Ctrl+C to stop all servers...")
        print("=" * 50)

        while self.running:
            # Check server health
            for server_id, process in list(self.processes.items()):
                if not process.is_alive():
                    print(f"⚠️ Server {server_id} died, restarting...")
                    self.start_server(server_id)
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description="Deploy AI model servers")
    parser.add_argument("--all", action="store_true", help="Start all servers")
    parser.add_argument("--stt", action="store_true", help="Start STT (Whisper) server")
    parser.add_argument("--tts", action="store_true", help="Start TTS server")
    parser.add_argument("--llm", action="store_true", help="Start LLM server")
    parser.add_argument("--face", action="store_true", help="Start face detection server")
    parser.add_argument("--list", action="store_true", help="List available servers")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu or cuda")

    args = parser.parse_args()

    if args.list:
        print("\n📋 Available Servers:")
        print("-" * 50)
        for server_id, config in SERVER_CONFIGS.items():
            print(f"  --{server_id:6} : {config['name']:25} (port {config['port']})")
        print("-" * 50)
        return

    # Update device setting
    if args.device:
        for config in SERVER_CONFIGS.values():
            config["device"] = args.device

    # Determine which servers to start
    servers_to_start = []
    if args.all:
        servers_to_start = list(SERVER_CONFIGS.keys())
    else:
        if args.stt:
            servers_to_start.append("stt")
        if args.tts:
            servers_to_start.append("tts")
        if args.llm:
            servers_to_start.append("llm")
        if args.face:
            servers_to_start.append("face")

    if not servers_to_start:
        parser.print_help()
        print("\n⚠️ No servers specified. Use --all or specify individual servers.")
        return

    print("=" * 50)
    print("🚀 Multi-Model Deployment Server")
    print("=" * 50)
    print(f"Device: {args.device}")
    print(f"Servers: {', '.join(servers_to_start)}")
    print("=" * 50)

    manager = ServerManager()
    manager.start_servers(servers_to_start)
    manager.wait()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
