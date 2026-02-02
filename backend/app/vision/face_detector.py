"""
NeuroPulse Face Detector - Phase 1, 2, 3, 4A & 4B
Real-time webcam face landmark detection using MediaPipe Tasks API.
Integrated with feature extraction, baseline calibration, and hybrid ML/rule classification.

Usage:
    python -m app.vision.face_detector

Requirements:
    - MediaPipe face_landmarker.task model (auto-downloaded if missing)
"""

import sys
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from app.features.extractor import FeatureExtractor
from app.baseline.calibrator import BaselineCalibrator
from app.classifier.hybrid_classifier import HybridClassifier
from app.classifier.state_machine import StateMachine
from app.recommendations.recommender import AdaptiveRecommender, print_recommendation


# Model configuration
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"

# Drawing configuration
LANDMARK_COLOR = (0, 255, 0)  # Green
LANDMARK_RADIUS = 1
FPS_COLOR = (0, 255, 255)  # Yellow
FPS_POSITION = (10, 30)
FPS_FONT_SCALE = 0.7
FPS_THICKNESS = 2


class FPSCounter:
    """Rolling average FPS counter."""

    def __init__(self, window_size: int = 30):
        self._timestamps: deque = deque(maxlen=window_size)

    def tick(self) -> float:
        """Record a frame and return current FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        
        if len(self._timestamps) < 2:
            return 0.0
        
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        
        return (len(self._timestamps) - 1) / elapsed


class FaceDetector:
    """Real-time face landmark detector using MediaPipe Tasks API."""

    def __init__(self, camera_id: int = 0, calibration_duration: float = 60.0):
        self._camera_id = camera_id
        self._cap: Optional[cv2.VideoCapture] = None
        self._landmarker: Optional[mp_vision.FaceLandmarker] = None
        self._fps_counter = FPSCounter()
        self._feature_extractor = FeatureExtractor()
        self._baseline_calibrator = BaselineCalibrator(calibration_duration=calibration_duration)
        self._classifier: Optional[HybridClassifier] = None  # Initialized after calibration
        self._state_machine = StateMachine(initial_state="NORMAL", confirmation_frames=5)
        self._recommender: Optional[AdaptiveRecommender] = None  # Initialized after calibration
        self._running = False
        self._last_source: str = ""  # Track ML vs RULE for state change logging
        
        # Set up state change callback
        self._state_machine.set_on_state_change(self._on_state_change)
    
    def _on_state_change(self, old_state: str, new_state: str) -> None:
        """Callback for state changes."""
        print(f"\n{'='*50}")
        print(f"STATE CHANGE: {old_state} -> {new_state} (source: {self._last_source})")
        print(f"{'='*50}\n")

    def _ensure_model(self) -> bool:
        """Download model if not present. Returns True if model is available."""
        if MODEL_PATH.exists():
            return True

        print(f"Downloading face landmarker model...")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print(f"Model downloaded to: {MODEL_PATH}")
            return True
        except Exception as e:
            print(f"ERROR: Failed to download model: {e}", file=sys.stderr)
            return False

    def _init_landmarker(self) -> bool:
        """Initialize MediaPipe FaceLandmarker. Returns True on success."""
        if not self._ensure_model():
            return False

        try:
            base_options = mp_tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH),
                delegate=mp_tasks.BaseOptions.Delegate.CPU,  # Explicit CPU (GPU not widely supported)
            )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,  # VIDEO mode for faster tracking
                num_faces=1,
                min_face_detection_confidence=0.3,  # Lower threshold for faster detection
                min_face_presence_confidence=0.3,
                min_tracking_confidence=0.3,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            print(f"Face landmarker initialized (VIDEO mode, 480x360)")
            return True
        except Exception as e:
            print(f"ERROR: Failed to initialize FaceLandmarker: {e}", file=sys.stderr)
            return False

    def open_camera(self, camera_id: Optional[int] = None) -> bool:
        """Open webcam. Returns True on success."""
        if camera_id is not None:
            self._camera_id = camera_id

        self._cap = cv2.VideoCapture(self._camera_id)  # Default backend (may be faster than CAP_DSHOW)
        
        if not self._cap.isOpened():
            print(f"ERROR: Cannot open camera {self._camera_id}", file=sys.stderr)
            return False

        # Set camera properties for better performance
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # MJPG for faster decode
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return True

    def read_frame(self) -> Optional[np.ndarray]:
        """Read a frame from the camera. Returns None on failure."""
        if self._cap is None or not self._cap.isOpened():
            return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None

        return frame

    def detect_landmarks(self, frame: np.ndarray, timestamp_ms: int) -> Optional[list]:
        """
        Detect face landmarks in a frame.
        
        Args:
            frame: BGR image from camera
            timestamp_ms: Frame timestamp in milliseconds (must be monotonically increasing)
        
        Returns list of normalized landmarks or None if no face detected.
        """
        if self._landmarker is None:
            return None

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        try:
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            
            if result.face_landmarks:
                return result.face_landmarks[0]  # First face only
            return None
        except Exception as e:
            print(f"ERROR: Detection failed: {e}", file=sys.stderr)
            return None

    def draw_landmarks(
        self,
        frame: np.ndarray,
        landmarks: list,
    ) -> np.ndarray:
        """Draw face landmarks on the frame."""
        if landmarks is None:
            return frame

        h, w = frame.shape[:2]

        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), LANDMARK_RADIUS, LANDMARK_COLOR, -1)

        return frame

    def _draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """Draw FPS counter on the frame."""
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            FPS_POSITION,
            cv2.FONT_HERSHEY_SIMPLEX,
            FPS_FONT_SCALE,
            FPS_COLOR,
            FPS_THICKNESS,
        )
        return frame

    def _draw_state(self, frame: np.ndarray, state: str) -> np.ndarray:
        """Draw cognitive state on the frame."""
        # State colors (BGR)
        state_colors = {
            "FOCUSED": (0, 255, 0),      # Green
            "NORMAL": (255, 255, 255),   # White
            "OVERLOADED": (0, 165, 255), # Orange
            "FATIGUED": (0, 0, 255),     # Red
        }
        
        color = state_colors.get(state, (255, 255, 255))
        
        # Draw state text at top-right
        h, w = frame.shape[:2]
        text_size = cv2.getTextSize(state, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        x = w - text_size[0] - 10
        y = 35
        
        cv2.putText(
            frame,
            state,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )
        return frame

    def _cleanup(self) -> None:
        """Release resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

        cv2.destroyAllWindows()

    def run(self) -> None:
        """Main loop: capture, detect, draw, display."""
        print("NeuroPulse Face Detector - Phase 1, 2 & 3")
        print("Press 'q' or ESC to exit")
        print("Press 'c' to start calibration")
        print("-" * 50)

        # Initialize components
        if not self._init_landmarker():
            return

        if not self.open_camera():
            return

        self._running = True
        window_name = "NeuroPulse - Face Detection"
        frame_timestamp_ms = 0  # Monotonically increasing timestamp for VIDEO mode
        frame_count = 0  # For frame skipping
        last_landmarks = None  # Cache landmarks for skipped frames
        
        # Start calibration if no existing baseline
        if not self._baseline_calibrator.is_calibrated():
            self._baseline_calibrator.start_calibration()

        try:
            while self._running:
                frame = self.read_frame()
                if frame is None:
                    print("ERROR: Failed to read frame", file=sys.stderr)
                    break

                frame_count += 1
                
                # Only run landmark detection every frame during calibration,
                # or every 2nd frame after calibration (for smoother display)
                run_detection = True
                if self._baseline_calibrator.is_calibrated() and frame_count % 2 == 0:
                    run_detection = False
                
                if run_detection:
                    # Increment timestamp for VIDEO mode (must be monotonically increasing)
                    frame_timestamp_ms += 33  # ~30 FPS
                    
                    # Detect landmarks
                    landmarks = self.detect_landmarks(frame, frame_timestamp_ms)
                    if landmarks:
                        last_landmarks = landmarks
                else:
                    landmarks = last_landmarks
                
                if landmarks:
                    frame = self.draw_landmarks(frame, landmarks)
                    # Extract features
                    features = self._feature_extractor.update(landmarks, time.time())
                    
                    # Update calibration or normalize and classify
                    if self._baseline_calibrator.is_calibrating():
                        self._baseline_calibrator.update(features)
                    elif self._baseline_calibrator.is_calibrated():
                        # Initialize hybrid classifier after calibration (lazy init)
                        if self._classifier is None:
                            print("\nInitializing hybrid ML/Rule classifier...")
                            self._classifier = HybridClassifier(auto_train=True)
                            self._recommender = AdaptiveRecommender()
                            print("Hybrid classifier and recommender ready.\n")
                        
                        # Normalize features
                        normalized = self._baseline_calibrator.normalize(features)
                        
                        # Classify cognitive state using hybrid classifier
                        result = self._classifier.classify(normalized)
                        raw_state = result.state
                        self._last_source = result.source
                        
                        # Update state machine (handles hysteresis)
                        confirmed_state = self._state_machine.update(raw_state)
                        
                        # Process recommendation (Phase 5)
                        if self._recommender is not None:
                            rec_result = self._recommender.update(
                                state=confirmed_state,
                                confidence=result.confidence,
                            )
                            if rec_result.should_display:
                                print_recommendation(rec_result)
                        
                        # DEBUG: Show classification info every 2 seconds
                        current_sec = int(time.time())
                        if not hasattr(self, '_last_debug_sec'):
                            self._last_debug_sec = 0
                        if current_sec != self._last_debug_sec and current_sec % 2 == 0:
                            print(f"{result.source} | {result.state} ({result.confidence:.1%}) | "
                                  f"EAR:{normalized.get('ear_avg', 0):+.2f} "
                                  f"Blink:{normalized.get('blink_rate', 0):+.2f} "
                                  f"Gaze:{normalized.get('gaze_stability', 0):+.2f} "
                                  f"Motion:{normalized.get('motion_energy', 0):+.2f}")
                            self._last_debug_sec = current_sec
                        
                        # Draw state on frame
                        frame = self._draw_state(frame, confirmed_state)

                # Update and draw FPS
                fps = self._fps_counter.tick()
                frame = self._draw_fps(frame, fps)

                # Upscale frame for better visibility
                display_frame = cv2.resize(frame, (720, 540), interpolation=cv2.INTER_LINEAR)
                
                # Display
                cv2.imshow(window_name, display_frame)

                # Handle input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("Exit requested by user")
                    break
                elif key == ord('c'):  # 'c' to start calibration
                    self._baseline_calibrator.start_calibration()

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self._cleanup()
            print("Cleanup complete")


def main() -> None:
    """Entry point."""
    detector = FaceDetector(camera_id=0, calibration_duration=30.0)  # 30s calibration for testing
    detector.run()


if __name__ == "__main__":
    main()
