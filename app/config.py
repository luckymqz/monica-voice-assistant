"""
Remote API Configuration
========================
All services use OpenAI-compatible API format.
Defaults target the local OpenAI proxy on port 8010.
Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) in your environment.
"""

import os

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8010/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")

# LLM Configuration (OpenAI-compatible)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", OPENAI_BASE_URL)
LLM_API_KEY = os.getenv("LLM_API_KEY", OPENAI_API_KEY)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# STT (Speech-to-Text) Configuration - OpenAI Whisper API compatible
STT_BASE_URL = os.getenv("STT_BASE_URL", OPENAI_BASE_URL)  # Whisper API server
STT_API_KEY = os.getenv("STT_API_KEY", OPENAI_API_KEY)
STT_MODEL = os.getenv("STT_MODEL", "whisper-1")
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en")

# TTS (Text-to-Speech) Configuration - OpenAI TTS API compatible
TTS_BASE_URL = os.getenv("TTS_BASE_URL", OPENAI_BASE_URL)  # TTS API server
TTS_API_KEY = os.getenv("TTS_API_KEY", OPENAI_API_KEY)
TTS_MODEL = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")

# Face Detection Configuration - Remote API
FACE_DETECTION_URL = "http://127.0.0.1:8003/detect"  # Face detection API
FACE_DETECTION_API_KEY = "EMPTY"

# Camera Configuration
CAMERA_INDEX = 0
FRAME_SIZE = (640, 480)
SHOW_CAMERA_WINDOW = True

# Behavior Configuration
GREETING_TEXT = "Hello, I'm Monica. How can I help you?"
FAREWELL_TEXT = "Goodbye, have a wonderful day!"
WAKE_WORDS = ["hey monica", "hey, monica", "hey monika", "monica"]
USE_WAKE_WORD = False  # Set False to trigger by face detection instead of wake word
PERSON_LEAVE_TIMEOUT = 3.0

# Audio Configuration
SAMPLE_RATE = 16000
MIN_SPEECH_DURATION = 0.8
SILENCE_DURATION = 1.2
MAX_RECORD_DURATION = 10.0
