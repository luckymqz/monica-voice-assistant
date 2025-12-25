#!/bin/bash
#
# Start All Model Servers
# =======================
# Launches STT, TTS, LLM, and Face Detection servers in background.
#
# Usage:
#   ./start_servers.sh          # Start all servers (CPU)
#   ./start_servers.sh cuda     # Start all servers (GPU)
#   ./start_servers.sh stop     # Stop all servers
#

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

DEVICE="${1:-cpu}"
PIDS_FILE="/tmp/voice_assistant_pids.txt"

PYTHON_BIN="${PYTHON:-}"
if [ -z "$PYTHON_BIN" ] && [ -n "$CONDA_PREFIX" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    PYTHON_BIN="$CONDA_PREFIX/bin/python"
fi
if [ -z "$PYTHON_BIN" ] && [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
fi
if [ -z "$PYTHON_BIN" ] && [ -x "$HOME/miniconda3/envs/voiceassistant/bin/python" ]; then
    PYTHON_BIN="$HOME/miniconda3/envs/voiceassistant/bin/python"
fi
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python || command -v python3 || true)"
fi
if [ -z "$PYTHON_BIN" ]; then
    echo "python not found; set PYTHON env var to your interpreter" >&2
    exit 1
fi

# Prefer the interpreter's prefix for libstdc++
PY_PREFIX="${CONDA_PREFIX:-$(dirname "$(dirname "$PYTHON_BIN")")}"
if [ -f "$PY_PREFIX/lib/libstdc++.so.6" ]; then
    # Ensure the newer libstdc++ from the env is picked up before system libs
    case ":${LD_PRELOAD:-}:" in
        *":$PY_PREFIX/lib/libstdc++.so.6:"*) ;;
        *) export LD_PRELOAD="$PY_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
    esac
    export LD_LIBRARY_PATH="$PY_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONNOUSERSITE=1

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

start_servers() {
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  Starting Voice Assistant Servers${NC}"
    echo -e "${GREEN}  Device: $DEVICE${NC}"
    echo -e "${GREEN}========================================${NC}"

    # Clear old PIDs
    > "$PIDS_FILE"

    # Start STT Server
    echo -e "\n${YELLOW}Starting STT Server (port 8001)...${NC}"
    "$PYTHON_BIN" server_stt.py --port 8001 --model small --device "$DEVICE" > /tmp/stt_server.log 2>&1 &
    echo $! >> "$PIDS_FILE"
    echo -e "${GREEN}✓ STT Server started (PID: $!)${NC}"

    sleep 2

    # Start TTS Server
    echo -e "\n${YELLOW}Starting TTS Server (port 8002)...${NC}"
    "$PYTHON_BIN" server_tts.py --port 8002 --device "$DEVICE" > /tmp/tts_server.log 2>&1 &
    echo $! >> "$PIDS_FILE"
    echo -e "${GREEN}✓ TTS Server started (PID: $!)${NC}"

    sleep 2

    # Start LLM Server
    echo -e "\n${YELLOW}Starting LLM Server (port 8000)...${NC}"
    "$PYTHON_BIN" server_llm.py --port 8000 --model Qwen/Qwen2.5-1.5B-Instruct --device "$DEVICE" > /tmp/llm_server.log 2>&1 &
    echo $! >> "$PIDS_FILE"
    echo -e "${GREEN}✓ LLM Server started (PID: $!)${NC}"

    sleep 2

    # Start Face Detection Server
    echo -e "\n${YELLOW}Starting Face Detection Server (port 8003)...${NC}"
    "$PYTHON_BIN" server_face.py --port 8003 --model yolov8n.pt --device "$DEVICE" > /tmp/face_server.log 2>&1 &
    echo $! >> "$PIDS_FILE"
    echo -e "${GREEN}✓ Face Detection Server started (PID: $!)${NC}"

    echo -e "\n${GREEN}========================================${NC}"
    echo -e "${GREEN}  All Servers Started!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo -e "\nServer Endpoints:"
    echo -e "  STT:  http://localhost:8001/v1/audio/transcriptions"
    echo -e "  TTS:  http://localhost:8002/v1/audio/speech"
    echo -e "  LLM:  http://localhost:8000/v1/chat/completions"
    echo -e "  Face: http://localhost:8003/detect"
    echo -e "\nLogs:"
    echo -e "  tail -f /tmp/stt_server.log"
    echo -e "  tail -f /tmp/tts_server.log"
    echo -e "  tail -f /tmp/llm_server.log"
    echo -e "  tail -f /tmp/face_server.log"
    echo -e "\nTo stop: ./start_servers.sh stop"
}

stop_servers() {
    echo -e "${YELLOW}Stopping all servers...${NC}"

    if [ -f "$PIDS_FILE" ]; then
        while read pid; do
            if kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null
                echo -e "${GREEN}Stopped process $pid${NC}"
            fi
        done < "$PIDS_FILE"
        rm -f "$PIDS_FILE"
    fi

    # Also kill by name
    pkill -f "server_stt.py" 2>/dev/null
    pkill -f "server_tts.py" 2>/dev/null
    pkill -f "server_llm.py" 2>/dev/null
    pkill -f "server_face.py" 2>/dev/null

    echo -e "${GREEN}All servers stopped.${NC}"
}

status_servers() {
    echo -e "${GREEN}Server Status:${NC}"
    echo -e "  STT (8001):  $(curl -s http://localhost:8001/health 2>/dev/null || echo 'Not running')"
    echo -e "  TTS (8002):  $(curl -s http://localhost:8002/health 2>/dev/null || echo 'Not running')"
    echo -e "  LLM (8000):  $(curl -s http://localhost:8000/health 2>/dev/null || echo 'Not running')"
    echo -e "  Face (8003): $(curl -s http://localhost:8003/health 2>/dev/null || echo 'Not running')"
}

case "$1" in
    stop)
        stop_servers
        ;;
    status)
        status_servers
        ;;
    cuda|cpu)
        start_servers
        ;;
    *)
        if [ -z "$1" ]; then
            start_servers
        else
            echo "Usage: $0 [cpu|cuda|stop|status]"
            exit 1
        fi
        ;;
esac
