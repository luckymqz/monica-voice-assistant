"""
Voice Assistant - Remote API Version
=====================================
All AI processing is done via remote APIs.
Only camera capture and audio I/O are local.

Features:
1. Camera captures frames, sends to remote face detection API
2. Audio is recorded locally, sent to remote STT API
3. Text is sent to remote LLM API for response
4. Response text is sent to remote TTS API, audio played locally
"""

import signal
import threading
import time
from pathlib import Path
from typing import Optional

import cv2

# Ensure project root is on sys.path when executed directly
ROOT_DIR = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import config  # noqa: E402
from app.audio_module import AudioModule  # noqa: E402
from app.camera_module import CameraModule  # noqa: E402
from app.face_detection import FaceDetector  # noqa: E402
from app.llm_module import LLMModule  # noqa: E402
from app.tts_module import TTSModule  # noqa: E402


class VoiceAssistant:
    def __init__(self):
        """Initialize voice assistant with remote APIs."""
        # Modules
        self.camera: Optional[CameraModule] = None
        self.detector: Optional[FaceDetector] = None
        self.audio: Optional[AudioModule] = None
        self.llm: Optional[LLMModule] = None
        self.tts: Optional[TTSModule] = None

        # State
        self.running = False
        self.person_present = False
        self.last_person_seen_time = 0
        self.in_conversation = False

        # Threads
        self.camera_thread: Optional[threading.Thread] = None
        self.detection_thread: Optional[threading.Thread] = None

        # Thread lock
        self.state_lock = threading.Lock()

    def initialize_modules(self) -> bool:
        """Initialize all modules."""
        print("=" * 50)
        print("🚀 Initializing Voice Assistant (Remote API Mode)...")
        print("=" * 50)

        success = True

        # 1. Camera module (local)
        print("\n📹 Initializing camera...")
        self.camera = CameraModule(
            camera_index=config.CAMERA_INDEX,
            frame_size=config.FRAME_SIZE
        )
        if not self.camera.start():
            print("⚠️ Camera init failed, visual detection disabled")
            self.camera = None

        # 2. Face detector (remote API)
        if self.camera:
            print("\n👤 Initializing face detector (remote)...")
            self.detector = FaceDetector(
                detection_url=config.FACE_DETECTION_URL,
                api_key=config.FACE_DETECTION_API_KEY,
            )
            self.detector.initialize()

        # 3. Audio/STT module (remote API)
        print("\n🎤 Initializing audio/STT module (remote)...")
        self.audio = AudioModule(
            stt_base_url=config.STT_BASE_URL,
            stt_api_key=config.STT_API_KEY,
            stt_model=config.STT_MODEL,
        )
        if not self.audio.initialize():
            print("❌ Audio module init failed")
            success = False

        # 4. LLM module (remote API)
        print("\n🤖 Initializing LLM module (remote)...")
        self.llm = LLMModule(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            model=config.LLM_MODEL,
        )
        self.llm.initialize()

        # 5. TTS module (remote API)
        print("\n🔊 Initializing TTS module (remote)...")
        self.tts = TTSModule(
            tts_base_url=config.TTS_BASE_URL,
            tts_api_key=config.TTS_API_KEY,
            tts_model=config.TTS_MODEL,
            voice=config.TTS_VOICE,
        )
        self.tts.initialize()

        # 6. Calibrate microphone
        if self.audio:
            print("\n🎙️ Calibrating microphone...")
            self.audio.calibrate_noise()

        print("\n" + "=" * 50)
        if success:
            print("✅ All modules initialized!")
        else:
            print("⚠️ Some modules failed to initialize")
        print("=" * 50 + "\n")

        return success

    def camera_display_loop(self):
        """Camera display loop (runs in separate thread)."""
        while self.running and self.camera:
            frame = self.camera.get_frame()
            if frame is not None:
                # Draw detection boxes if available
                if self.detector:
                    frame = self.detector.draw_detections(frame)

                # Add status text
                status = "Talking" if self.in_conversation else ("Person detected" if self.person_present else "Waiting")
                cv2.putText(frame, f"Status: {status}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("Voice Assistant", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

            time.sleep(0.03)

    def detection_loop(self):
        """Person detection loop (runs in separate thread)."""
        while self.running and self.camera and self.detector:
            frame = self.camera.get_frame()
            if frame is not None:
                person_detected = self.detector.detect_person(frame)

                with self.state_lock:
                    if person_detected:
                        self.last_person_seen_time = time.time()
                        if not self.person_present:
                            self.person_present = True
                            print("👋 Person detected!")
                    else:
                        if self.person_present:
                            elapsed = time.time() - self.last_person_seen_time
                            if elapsed > config.PERSON_LEAVE_TIMEOUT:
                                self.person_present = False
                                print("👋 Person left")

            time.sleep(0.1)

    def conversation_loop(self):
        """Main conversation loop."""
        while self.running:
            if config.USE_WAKE_WORD:
                # Wake word mode
                if self.audio:
                    print("\n" + "=" * 50)
                    print("💤 Waiting for wake word 'Hey, Monica'...")
                    print("=" * 50)

                    if not self.audio.listen_for_wake_word(config.WAKE_WORDS):
                        continue

                    # Wake word detected, play greeting
                    if self.tts:
                        print("🎵 Playing greeting...")
                        self.tts.speak(config.GREETING_TEXT, blocking=True)

                    # Enter conversation
                    self._handle_conversation()

            else:
                # Face detection mode
                if self.camera and self.detector:
                    if not self.person_present:
                        time.sleep(0.5)
                        continue

                    # Person detected, play greeting
                    if self.tts:
                        print("🎵 Playing greeting...")
                        self.tts.speak(config.GREETING_TEXT, blocking=True)

                    # Enter conversation
                    self._handle_conversation()

    def _handle_conversation(self):
        """Handle a complete conversation session."""
        max_silence_rounds = 2

        while self.running:
            with self.state_lock:
                self.in_conversation = True

            try:
                if self.audio:
                    user_text = self.audio.record_and_transcribe()

                    if user_text:
                        print(f"👤 User: {user_text}")

                        # Check for end keywords
                        end_keywords = ["goodbye", "bye", "exit", "quit", "end", "stop"]
                        if any(keyword in user_text.lower() for keyword in end_keywords):
                            print("👋 End keyword detected")
                            if self.tts:
                                self.tts.speak(config.FAREWELL_TEXT, blocking=True)
                            break

                        # Generate LLM response
                        if self.llm:
                            print("🤖 Generating response...")
                            response = self.llm.generate(user_text)
                            print(f"🤖 Monica: {response}")

                            # Play response
                            if self.tts and response:
                                self.tts.speak(response, blocking=True)

                        max_silence_rounds = 2
                    else:
                        max_silence_rounds -= 1
                        if max_silence_rounds <= 0:
                            print("⏰ No speech detected, ending conversation")
                            if self.tts:
                                self.tts.speak("Okay, if you need me, just say Hey Monica again.", blocking=True)
                            break
                        time.sleep(0.5)
                else:
                    time.sleep(1)

            except Exception as e:
                print(f"❌ Conversation error: {e}")
                time.sleep(1)

            finally:
                with self.state_lock:
                    self.in_conversation = False

    def run(self):
        """Run the voice assistant."""
        if not self.initialize_modules():
            print("❌ Initialization failed, cannot start")
            return

        self.running = True

        # Signal handlers
        def signal_handler(_sig, _frame):
            print("\n⚠️ Interrupt received, exiting...")
            self.running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        print("🎯 Voice Assistant started!")
        print("📌 Press Ctrl+C or 'q' in camera window to exit")
        print("-" * 50)

        # Start camera display thread
        if self.camera and config.SHOW_CAMERA_WINDOW:
            self.camera_thread = threading.Thread(target=self.camera_display_loop, daemon=True)
            self.camera_thread.start()

        # Start detection thread
        if self.camera and self.detector:
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()

        # Run main conversation loop
        try:
            self.conversation_loop()
        except KeyboardInterrupt:
            print("\n⚠️ User interrupted")
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        print("\n🧹 Cleaning up...")

        self.running = False

        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=2)
        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join(timeout=2)

        if self.tts:
            self.tts.stop_speaking()

        if self.camera:
            self.camera.stop()

        cv2.destroyAllWindows()
        print("✅ Cleanup complete")


def main():
    """Main entry point."""
    print("🎯 Starting Voice Assistant (Remote API Mode)")
    print("=" * 50)

    # Check required libraries
    required = [
        ('cv2', 'opencv-python'),
        ('sounddevice', 'sounddevice'),
        ('numpy', 'numpy'),
        ('requests', 'requests'),
        ('openai', 'openai'),
    ]

    missing = []
    for module, pip_name in required:
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print(f"❌ Missing libraries: {', '.join(missing)}")
        print(f"   pip install {' '.join(missing)}")
        return

    # Print config
    print("\n📋 Configuration:")
    print(f"   LLM API:  {config.LLM_BASE_URL}")
    print(f"   STT API:  {config.STT_BASE_URL}")
    print(f"   TTS API:  {config.TTS_BASE_URL}")
    print(f"   Face API: {config.FACE_DETECTION_URL}")
    print()

    # Run assistant
    assistant = VoiceAssistant()
    assistant.run()


if __name__ == "__main__":
    main()
