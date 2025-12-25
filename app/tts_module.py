"""
TTS Module - Remote Text-to-Speech
==================================
Uses OpenAI-compatible TTS API for speech synthesis.
All processing happens on remote server, no local model loading.
"""

import io
import threading
import time
from typing import Optional

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

from app import config


class TTSModule:
    def __init__(
        self,
        tts_base_url: str = None,
        tts_api_key: str = None,
        tts_model: str = None,
        voice: str = None,
    ):
        """
        TTS module using remote OpenAI-compatible TTS API.

        :param tts_base_url: TTS API base URL
        :param tts_api_key: API key
        :param tts_model: Model name (e.g., "tts-1")
        :param voice: Voice name (e.g., "alloy", "echo", "fable", etc.)
        """
        self.tts_base_url = (tts_base_url or config.TTS_BASE_URL).rstrip("/")
        self.tts_api_key = tts_api_key or config.TTS_API_KEY
        self.tts_model = tts_model or config.TTS_MODEL
        self.voice = voice or config.TTS_VOICE

        self.is_speaking = False
        self.speaking_lock = threading.Lock()

    def initialize(self) -> bool:
        """Initialize TTS module (test API connection)."""
        try:
            print(f"🔗 TTS API: {self.tts_base_url}")
            print(f"🔊 Voice: {self.voice}")
            return True
        except Exception as e:
            print(f"❌ TTS module init failed: {e}")
            return False

    # Alias for backward compatibility
    def load_model(self) -> bool:
        """Alias for initialize() - for backward compatibility."""
        return self.initialize()

    def synthesize_speech(self, text: str) -> Optional[np.ndarray]:
        """
        Synthesize speech using remote TTS API.

        :param text: Text to synthesize
        :return: Audio data as numpy array, or None on failure
        """
        if not text or not text.strip():
            return None

        try:
            print(f"🎵 Synthesizing: {text[:50]}...")

            headers = {
                "Content-Type": "application/json",
            }
            if self.tts_api_key and self.tts_api_key != "EMPTY":
                headers["Authorization"] = f"Bearer {self.tts_api_key}"

            payload = {
                "model": self.tts_model,
                "input": text,
                "voice": self.voice,
                "response_format": "wav",  # Request WAV format for easy processing
            }

            response = requests.post(
                f"{self.tts_base_url}/audio/speech",
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()

            # Parse audio from response
            audio_data, sample_rate = sf.read(io.BytesIO(response.content), dtype="float32")

            print("✅ Speech synthesis complete")
            return audio_data, sample_rate

        except requests.exceptions.RequestException as e:
            print(f"❌ TTS API error: {e}")
            return None
        except Exception as e:
            print(f"❌ Speech synthesis failed: {e}")
            return None

    def play_audio(self, audio_data: np.ndarray, sample_rate: int = 24000) -> bool:
        """
        Play audio data.

        :param audio_data: Audio data as numpy array
        :param sample_rate: Sample rate of the audio
        :return: True if successful
        """
        try:
            with self.speaking_lock:
                self.is_speaking = True

                # Get output device sample rate
                output_info = sd.query_devices(kind='output')
                output_rate = int(output_info['default_samplerate'])

                # Resample if needed
                if sample_rate != output_rate:
                    import scipy.signal
                    num_samples = int(len(audio_data) * output_rate / sample_rate)
                    audio_data = scipy.signal.resample(audio_data, num_samples).astype(np.float32)
                    print(f"🔊 Playing (resampled: {sample_rate}Hz -> {output_rate}Hz)")
                else:
                    print(f"🔊 Playing (sample rate: {sample_rate}Hz)")

                sd.play(audio_data, samplerate=output_rate, blocking=True)

                print("✅ Playback complete")
                self.is_speaking = False
                return True

        except Exception as e:
            print(f"❌ Audio playback failed: {e}")
            self.is_speaking = False
            return False

    def speak(self, text: str, blocking: bool = True) -> bool:
        """
        Convert text to speech and play.

        :param text: Text to speak
        :param blocking: Whether to block until playback is complete
        :return: True if successful
        """
        if not text or not text.strip():
            return False

        def _speak_worker():
            result = self.synthesize_speech(text)
            if result is None:
                return False
            audio_data, sample_rate = result
            return self.play_audio(audio_data, sample_rate)

        if blocking:
            return _speak_worker()
        else:
            thread = threading.Thread(target=_speak_worker, daemon=True)
            thread.start()
            return True

    def speak_greeting(self, greeting_text: str = None) -> bool:
        """Play greeting message."""
        if greeting_text is None:
            greeting_text = config.GREETING_TEXT
        return self.speak(greeting_text, blocking=False)

    def stop_speaking(self):
        """Stop current playback."""
        try:
            sd.stop()
            self.is_speaking = False
            print("🛑 Playback stopped")
        except Exception as e:
            print(f"❌ Stop playback failed: {e}")

    def is_currently_speaking(self) -> bool:
        """Check if currently speaking."""
        return self.is_speaking

    def wait_until_finished(self, timeout: float = 30.0):
        """Wait for playback to finish."""
        start_time = time.time()
        while self.is_speaking and (time.time() - start_time) < timeout:
            time.sleep(0.1)

    def set_voice(self, voice: str):
        """Set the voice to use."""
        self.voice = voice
        print(f"🎤 Voice set to: {voice}")
