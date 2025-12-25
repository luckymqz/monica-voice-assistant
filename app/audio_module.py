"""
Audio Module - Remote STT (Speech-to-Text)
==========================================
Uses OpenAI-compatible Whisper API for speech recognition.
All processing happens on remote server, no local model loading.
"""

import io
import time
from typing import Optional

import numpy as np
import requests
import sounddevice as sd

from app import config


class AudioModule:
    def __init__(
        self,
        stt_base_url: str = None,
        stt_api_key: str = None,
        stt_model: str = None,
        language: str = None,
        mic_index: int = None,
        sample_rate: int = None,
        min_speech_duration: float = None,
        silence_duration: float = None,
        max_record_duration: float = None,
    ):
        """
        Audio module using remote STT API.

        :param stt_base_url: STT API base URL (OpenAI-compatible)
        :param stt_api_key: API key
        :param stt_model: Model name (e.g., "whisper-1")
        :param language: Language code (e.g., "zh")
        :param mic_index: Microphone index, None for default
        :param sample_rate: Target sample rate
        :param min_speech_duration: Minimum speech duration
        :param silence_duration: Silence duration to stop recording
        :param max_record_duration: Maximum recording duration
        """
        # API configuration
        self.stt_base_url = (stt_base_url or config.STT_BASE_URL).rstrip("/")
        self.stt_api_key = stt_api_key or config.STT_API_KEY
        self.stt_model = stt_model or config.STT_MODEL
        self.language = language or config.STT_LANGUAGE

        # Audio configuration
        self.mic_index = mic_index
        self.target_sample_rate = sample_rate or config.SAMPLE_RATE
        self.min_speech_duration = min_speech_duration or config.MIN_SPEECH_DURATION
        self.silence_duration = silence_duration or config.SILENCE_DURATION
        self.max_record_duration = max_record_duration or config.MAX_RECORD_DURATION

        self.noise_threshold = None

        # Setup audio device
        if mic_index is not None:
            sd.default.device = (mic_index, None)

        # Get native sample rate
        device_info = sd.query_devices(kind='input')
        self.native_sample_rate = int(device_info['default_samplerate'])
        print(f"📍 Audio device: {device_info['name']}")
        print(f"📍 Sample rate: {self.native_sample_rate} Hz")

        sd.default.samplerate = self.native_sample_rate
        sd.default.channels = 1

    def initialize(self) -> bool:
        """Initialize audio module (test API connection)."""
        try:
            print(f"🔗 STT API: {self.stt_base_url}")
            # Optionally test API connection here
            return True
        except Exception as e:
            print(f"❌ Audio module init failed: {e}")
            return False

    def calibrate_noise(self, duration: float = 2.0) -> bool:
        """Calibrate ambient noise level."""
        try:
            print(f"🎤 Calibrating noise for {duration}s, please be quiet...")

            noise_data = sd.rec(
                int(duration * self.native_sample_rate),
                samplerate=self.native_sample_rate,
                channels=1,
                dtype="float32"
            )
            sd.wait()

            rms = np.sqrt(np.mean(noise_data**2))
            noise_db = 20 * np.log10(rms + 1e-9)
            self.noise_threshold = noise_db + 8.0

            print(f"✅ Noise calibration done, threshold: {self.noise_threshold:.1f} dB")
            return True

        except Exception as e:
            print(f"❌ Noise calibration failed: {e}")
            self.noise_threshold = -30.0
            return False

    def detect_speech_activity(self, audio_chunk: np.ndarray) -> bool:
        """Detect if there's speech activity in the audio chunk."""
        if self.noise_threshold is None:
            return True

        rms = np.sqrt(np.mean(audio_chunk**2))
        db_level = 20 * np.log10(rms + 1e-9)
        return db_level > self.noise_threshold

    def record_until_silence(self) -> Optional[np.ndarray]:
        """Record audio until silence is detected."""
        if self.noise_threshold is None:
            print("⚠️ Please calibrate noise first")
            return None

        print("🎤 Recording, please speak...")

        audio_buffer = []
        chunk_duration = 0.25
        chunk_samples = int(chunk_duration * self.native_sample_rate)

        silence_start_time = None
        recording_start_time = time.time()

        try:
            while True:
                chunk = sd.rec(
                    chunk_samples,
                    samplerate=self.native_sample_rate,
                    channels=1,
                    dtype="float32"
                )
                sd.wait()

                audio_buffer.append(chunk.flatten())

                has_speech = self.detect_speech_activity(chunk)

                if has_speech:
                    silence_start_time = None
                else:
                    if silence_start_time is None:
                        silence_start_time = time.time()
                    elif time.time() - silence_start_time >= self.silence_duration:
                        print("🔇 Silence detected, stopping recording")
                        break

                if time.time() - recording_start_time >= self.max_record_duration:
                    print("⏰ Max duration reached, stopping recording")
                    break

            if not audio_buffer:
                return None

            audio_data = np.concatenate(audio_buffer)

            duration = len(audio_data) / self.native_sample_rate
            if duration < self.min_speech_duration:
                print(f"⚠️ Recording too short ({duration:.1f}s), ignoring")
                return None

            print(f"✅ Recording done, duration: {duration:.1f}s")
            return audio_data

        except Exception as e:
            print(f"❌ Recording error: {e}")
            return None

    def transcribe_audio(self, audio_data: np.ndarray) -> Optional[str]:
        """Transcribe audio using remote Whisper API."""
        try:
            print("🔄 Transcribing via remote API...")

            # Convert to WAV format in memory
            import wave
            buffer = io.BytesIO()
            with wave.open(buffer, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self.native_sample_rate)
                # Convert float32 to int16
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())

            buffer.seek(0)

            # Call OpenAI-compatible Whisper API
            headers = {}
            if self.stt_api_key and self.stt_api_key != "EMPTY":
                headers["Authorization"] = f"Bearer {self.stt_api_key}"

            files = {
                "file": ("audio.wav", buffer, "audio/wav"),
            }
            data = {
                "model": self.stt_model,
                "language": self.language,
            }

            response = requests.post(
                f"{self.stt_base_url}/audio/transcriptions",
                headers=headers,
                files=files,
                data=data,
                timeout=30
            )
            response.raise_for_status()

            result = response.json()
            text = result.get("text", "").strip()

            if text:
                print(f"👤 Transcription: {text}")
                return text
            else:
                print("⚠️ No speech detected")
                return None

        except requests.exceptions.RequestException as e:
            print(f"❌ STT API error: {e}")
            return None
        except Exception as e:
            print(f"❌ Transcription error: {e}")
            return None

    def wait_for_long_speech(self) -> bool:
        """Wait until continuous speech is detected."""
        print("👂 Listening, please start speaking...")
        chunk_duration = 0.2
        chunk_samples = int(chunk_duration * self.native_sample_rate)
        speech_time = 0
        silence_time = 0

        while True:
            chunk = sd.rec(
                chunk_samples,
                samplerate=self.native_sample_rate,
                channels=1,
                dtype="float32"
            )
            sd.wait()

            has_speech = self.detect_speech_activity(chunk)
            if has_speech:
                speech_time += chunk_duration
                silence_time = 0
                if speech_time >= self.min_speech_duration:
                    print(f"✅ Detected {self.min_speech_duration}s speech, starting recording")
                    return True
            else:
                silence_time += chunk_duration
                speech_time = 0
                if silence_time > 5:
                    print("⌛ No speech detected, still listening...")
                    silence_time = 0

    def record_and_transcribe(self) -> Optional[str]:
        """Complete flow: wait for speech, record, and transcribe."""
        if not self.wait_for_long_speech():
            return None
        audio_data = self.record_until_silence()
        if audio_data is None:
            return None
        return self.transcribe_audio(audio_data)

    def listen_for_wake_word(self, wake_words: list = None) -> bool:
        """Listen for wake word."""
        if wake_words is None:
            wake_words = config.WAKE_WORDS

        print("👂 Listening for wake word 'Hey, Monica'...")

        chunk_duration = 2.0
        chunk_samples = int(chunk_duration * self.native_sample_rate)

        while True:
            try:
                chunk = sd.rec(
                    chunk_samples,
                    samplerate=self.native_sample_rate,
                    channels=1,
                    dtype="float32"
                )
                sd.wait()

                if not self.detect_speech_activity(chunk):
                    continue

                # Transcribe the chunk
                text = self.transcribe_audio(chunk.flatten())

                if text:
                    text_lower = text.lower()
                    print(f"🔍 Detected: {text}")

                    for wake_word in wake_words:
                        if wake_word.lower() in text_lower:
                            print(f"✅ Wake word detected: '{wake_word}'")
                            return True

            except Exception as e:
                print(f"⚠️ Wake word detection error: {e}")
                time.sleep(0.5)
