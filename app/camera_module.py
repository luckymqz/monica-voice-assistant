import queue
import threading
import time
from typing import Optional

import cv2
import numpy as np


class CameraModule:
    def __init__(self, camera_index=0, frame_size=(480, 360), max_queue_size=2):
        self.camera_index = camera_index
        self.frame_size = frame_size
        self.max_queue_size = max_queue_size
        self.frame_queue = queue.Queue(maxsize=max_queue_size)
        self.cap = None
        self.capture_thread = None
        self.running = False

    def start(self) -> bool:
        """Start the camera feed."""
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                print("❌ Unable to open camera")
                return False

            # Configure camera parameters
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
            self.cap.set(cv2.CAP_PROP_FPS, 60)  # Target FPS
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Keep buffer small

            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()

            print("✅ Camera started successfully")
            return True

        except Exception as e:
            print(f"❌ Failed to start camera: {e}")
            return False

    def _capture_loop(self):
        """Continuously capture frames from the camera."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Drop the oldest frame if the queue is full
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

            time.sleep(0.01)  # Prevent high CPU usage

    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest frame if available."""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        """Stop the camera and release resources."""
        self.running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        print("📹 Camera feed closed")
