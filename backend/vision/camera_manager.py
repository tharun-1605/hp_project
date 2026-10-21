"""Camera Manager for frame acquisition, resizing, throttling, and simulation."""
import cv2
import time
import math
import numpy as np
from typing import Tuple, Optional, Union
from backend.utils.logger import get_logger

logger = get_logger("CameraManager")

class CameraManager:
    """Manages video stream from phone camera, with hardware and simulation fallback."""
    def __init__(self, device: Union[int, str] = "phone", width: int = 640, height: int = 480, target_fps: int = 15):
        self.device = device
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.frame_count = 0
        self.start_time = time.time()
        self.current_fps = 0.0
        self.use_simulation = False
        self.latest_external_frame: Optional[np.ndarray] = None
        self.latest_external_time: float = 0.0

    def start(self) -> bool:
        """Initialize camera in phone-only mode or fallback if specifically configured."""
        dev_str = str(self.device).lower()
        if dev_str in ["phone", "mobile", "external"]:
            logger.info("Initializing CameraManager in PHONE CAMERA MODE (no webcam needed).")
            self.cap = None
            self.is_running = True
            return True

        logger.info(f"Opening hardware camera device: {self.device}")
        try:
            self.cap = cv2.VideoCapture(int(self.device) if str(self.device).isdigit() else self.device)
            if self.cap and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.is_running = True
                logger.info("Hardware camera opened successfully.")
                return True
        except Exception as e:
            logger.warning(f"Failed to open hardware camera ({e}). Using phone camera mode.")

        self.cap = None
        self.is_running = True
        return True

    def push_external_bytes(self, img_bytes: bytes) -> bool:
        """Receive raw JPEG binary bytes directly from mobile phone camera WebSocket."""
        try:
            if not img_bytes or len(img_bytes) < 100:
                return False
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is not None:
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                self.latest_external_frame = frame
                self.latest_external_time = time.time()
                return True
        except Exception as e:
            logger.error(f"Error processing external camera bytes: {e}")
        return False

    def push_external_frame(self, frame_b64: str) -> bool:
        """Receive base64 JPEG frame from external mobile device."""
        try:
            import base64
            img_bytes = base64.b64decode(frame_b64)
            return self.push_external_bytes(img_bytes)
        except Exception as e:
            logger.error(f"Error processing external base64 frame: {e}")
        return False

    def has_active_phone_feed(self) -> bool:
        """Check if phone camera stream is actively transmitting frames."""
        return self.latest_external_frame is not None and (time.time() - self.latest_external_time) < 3.5

    def read_frame(self) -> Tuple[bool, np.ndarray]:
        """Read a single frame from phone camera stream, or return waiting screen."""
        if not self.is_running:
            return False, self._create_blank_frame()

        # 1. Prioritize active phone camera frame (< 3.5s old)
        if self.has_active_phone_feed():
            self._update_fps()
            return True, self.latest_external_frame.copy()

        # 2. If hardware webcam was explicitly configured and opened
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))
                self._update_fps()
                return True, frame

        # 3. Default: Display waiting screen for phone camera stream
        frame = self._generate_waiting_frame()
        self._update_fps()
        return True, frame

    def _update_fps(self):
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        if elapsed >= 1.0:
            self.current_fps = round(self.frame_count / elapsed, 1)
            self.frame_count = 0
            self.start_time = time.time()

    def _generate_waiting_frame(self) -> np.ndarray:
        """Generate high-contrast informative waiting screen when phone camera is connecting."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Dark modern background with subtle grid lines
        img[:] = [18, 18, 22]

        # Draw tech border
        cv2.rectangle(img, (10, 10), (self.width - 10, self.height - 10), (0, 215, 255), 2)

        # Pulse indicator dot
        t = time.time()
        pulse = int(128 + 127 * math.sin(t * 3.0))
        cv2.circle(img, (40, 45), 10, (0, pulse, 255), -1)

        cv2.putText(img, "PHONE CAMERA MODE ACTIVE", (60, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(img, "VisionNav Offline AI Assistant", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.line(img, (40, 130), (self.width - 40, 130), (80, 80, 90), 1)

        cv2.putText(img, "Status: Awaiting live phone camera feed...", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "Open VisionNav mobile app on your phone", (40, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(img, "Phone rear camera streams directly via WebSocket", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Draw corridor guidelines for calibration
        left_x = int(self.width * 0.33)
        right_x = int(self.width * 0.67)
        cv2.line(img, (left_x, 320), (left_x, self.height - 30), (100, 100, 100), 1)
        cv2.line(img, (right_x, 320), (right_x, self.height - 30), (100, 100, 100), 1)
        cv2.putText(img, "LEFT", (int(self.width * 0.12), self.height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        cv2.putText(img, "CENTER", (int(self.width * 0.44), self.height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        cv2.putText(img, "RIGHT", (int(self.width * 0.78), self.height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

        return img

    def _create_blank_frame(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def stop(self):
        """Release camera resources."""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.latest_external_frame = None
        logger.info("CameraManager stopped.")

