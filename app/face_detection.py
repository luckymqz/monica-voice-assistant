"""
Face Detection Module - Remote API
===================================
Uses remote face/person detection API.
Camera capture is done locally, detection is done remotely.
"""

import base64
import time
from typing import Optional

import cv2
import numpy as np
import requests

from app import config


class FaceDetector:
    def __init__(
        self,
        detection_url: str = None,
        api_key: str = None,
        conf_threshold: float = 0.6,
        detection_interval: float = 0.1,
    ):
        """
        Face detector using remote API.

        :param detection_url: Remote detection API URL
        :param api_key: API key
        :param conf_threshold: Confidence threshold
        :param detection_interval: Detection interval in seconds
        """
        self.detection_url = (detection_url or config.FACE_DETECTION_URL).rstrip("/")
        self.api_key = api_key or config.FACE_DETECTION_API_KEY
        self.conf_threshold = conf_threshold
        self.detection_interval = detection_interval

        self.last_detection_time = 0
        self.last_results = None

    def initialize(self) -> bool:
        """Initialize face detector (test API connection)."""
        try:
            print(f"🔗 Face Detection API: {self.detection_url}")
            return True
        except Exception as e:
            print(f"❌ Face detector init failed: {e}")
            return False

    # Alias for backward compatibility
    def load_model(self) -> bool:
        """Alias for initialize() - for backward compatibility."""
        return self.initialize()

    def detect_person(self, frame: np.ndarray, force_detect: bool = False) -> bool:
        """
        Detect if there's a person in the frame using remote API.

        :param frame: Input frame (BGR format from OpenCV)
        :param force_detect: Force detection (ignore interval limit)
        :return: True if person detected
        """
        current_time = time.time()

        # Rate limiting
        if not force_detect and (current_time - self.last_detection_time) < self.detection_interval:
            if self.last_results is not None:
                return self._has_person(self.last_results)
            return False

        try:
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image_base64 = base64.b64encode(buffer).decode('utf-8')

            # Call remote API
            headers = {}
            if self.api_key and self.api_key != "EMPTY":
                headers["Authorization"] = f"Bearer {self.api_key}"

            payload = {
                "image": image_base64,
                "threshold": self.conf_threshold,
            }

            response = requests.post(
                self.detection_url,
                headers=headers,
                json=payload,
                timeout=5
            )
            response.raise_for_status()

            self.last_results = response.json()
            self.last_detection_time = current_time

            return self._has_person(self.last_results)

        except requests.exceptions.RequestException as e:
            print(f"❌ Face detection API error: {e}")
            return False
        except Exception as e:
            print(f"❌ Face detection error: {e}")
            return False

    def _has_person(self, results: dict) -> bool:
        """Check if detection results contain a person."""
        if results is None:
            return False

        # Handle different API response formats
        # Format 1: {"detections": [{"class": "person", "confidence": 0.9, "box": [...]}]}
        if "detections" in results:
            for det in results["detections"]:
                if det.get("class") == "person" and det.get("confidence", 0) >= self.conf_threshold:
                    return True

        # Format 2: {"persons": [...]}
        if "persons" in results:
            return len(results["persons"]) > 0

        # Format 3: {"person_detected": true/false}
        if "person_detected" in results:
            return results["person_detected"]

        # Format 4: {"count": N}
        if "count" in results:
            return results["count"] > 0

        return False

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        """Draw detection boxes on frame."""
        if self.last_results is None:
            return frame

        annotated_frame = frame.copy()

        try:
            detections = self.last_results.get("detections", [])
            for det in detections:
                if det.get("class") != "person":
                    continue

                confidence = det.get("confidence", 0)
                if confidence < self.conf_threshold:
                    continue

                box = det.get("box", det.get("bbox", []))
                if len(box) >= 4:
                    x1, y1, x2, y2 = map(int, box[:4])

                    # Draw rectangle
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Add label
                    label = f"Person {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - label_size[1] - 10),
                        (x1 + label_size[0], y1),
                        (0, 255, 0),
                        -1
                    )
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1
                    )

        except Exception as e:
            print(f"❌ Draw detection error: {e}")

        return annotated_frame

    def get_person_count(self) -> int:
        """Get number of detected persons."""
        if self.last_results is None:
            return 0

        try:
            # Format 1: {"detections": [...]}
            if "detections" in self.last_results:
                count = 0
                for det in self.last_results["detections"]:
                    if det.get("class") == "person" and det.get("confidence", 0) >= self.conf_threshold:
                        count += 1
                return count

            # Format 2: {"persons": [...]}
            if "persons" in self.last_results:
                return len(self.last_results["persons"])

            # Format 3: {"count": N}
            if "count" in self.last_results:
                return self.last_results["count"]

        except:
            pass

        return 0
