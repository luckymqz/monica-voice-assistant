# Monica Voice Assistant

OpenAI-compatible, camera-aware voice assistant that you can aim at real OpenAI endpoints or your own local stack. It watches for a person (or a wake word), records speech, runs STT → LLM → TTS, and plays the reply with minimal local CPU work.

## Why it’s interesting
- One binary, flexible backends: point it at OpenAI/Azure, vLLM, Groq, Ollama, or the bundled local stack.
- Cloud-speed or fully local: ships STT (Whisper), TTS (XTTS v2), LLM (Qwen2.5-1.5B), and YOLOv8 face detection servers.
- Natural triggers: wake word or camera presence with on-screen status overlay.
- Privacy-first: streaming-safe networking, in-memory audio; no recordings written to disk.

## System design
![System design](assets/system-design.png)

Camera → Face Detector API → presence flag  
Microphone → STT API (Whisper-compatible) → text → LLM API → reply → TTS API → speaker  
All HTTP calls use OpenAI-compatible routes (`/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/audio/speech`).

## Quickstart
Requirements: Python 3.11, microphone, speaker, and (optional) camera. GPU optional; defaults to CPU.

### 1) Install deps
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2A) Use OpenAI (fastest path)
```bash
export OPENAI_API_KEY=sk-...
python servers/openai_proxy/server_openai_proxy.py \
  --port 8010 --model gpt-4o-mini --tts-model gpt-4o-mini-tts --stt-model whisper-1
```
The proxy exposes OpenAI-format endpoints at `http://127.0.0.1:8010/v1`, which the app uses by default.

### 2B) Run fully local models (offline-friendly)
```bash
./servers/start_servers.sh cpu     # or ./servers/start_servers.sh cuda
```
Starts: LLM (Qwen2.5-1.5B) on 8000, STT (Whisper small) on 8001, TTS (XTTS v2) on 8002, face detection (YOLOv8n) on 8003. Check status with `./servers/start_servers.sh status`.

### 3) Launch the assistant
```bash
python app/main_application.py
```
- Default trigger is camera presence; set `USE_WAKE_WORD = True` in `app/config.py` for “Hey Monica”.
- Quit with `Ctrl+C` or press `q` in the camera window.

## Configuration knobs (env-first)
- `OPENAI_BASE_URL` / `OPENAI_API_KEY`: defaults to the local proxy (`http://127.0.0.1:8010/v1`, key `EMPTY`).
- `LLM_BASE_URL`, `STT_BASE_URL`, `TTS_BASE_URL`, `FACE_DETECTION_URL`: point to your own OpenAI-format servers.
- `LLM_MODEL`, `STT_MODEL`, `TTS_MODEL`, `TTS_VOICE`, `STT_LANGUAGE`: override models and voice.
- Behavior toggles in `app/config.py`: `USE_WAKE_WORD`, `GREETING_TEXT`, `FAREWELL_TEXT`, `PERSON_LEAVE_TIMEOUT`, `FRAME_SIZE`, `SHOW_CAMERA_WINDOW`.

## Project map
- `app/main_application.py`: orchestrator for camera presence + conversation loop.
- `app/audio_module.py`: local capture + remote Whisper/STT client.
- `app/llm_module.py`: OpenAI-compatible chat completions client.
- `app/tts_module.py`: remote TTS client + playback.
- `app/face_detection.py`: camera frames → remote YOLO API with overlay drawing.
- `servers/start_servers.sh`: one-shot launcher for local STT/TTS/LLM/YOLO services.
- `servers/openai_proxy/server_openai_proxy.py`: forwarder to real OpenAI (Chat, Whisper, TTS).
- `requirements.txt`: pinned versions for CV, audio, and model stacks.

## Sharing notes
- GitHub: pair the quickstart + system design graphic with a short demo gif of the camera overlay.
- LinkedIn: “OpenAI-compatible, presence-aware voice assistant with plug-in backends (cloud or fully local). Point it at OpenAI, vLLM, Groq, or Ollama.” Invite others to swap in their own endpoints.
