"""
NeuroPulse Feature Extractor - Phase 2
Real-time feature extraction from face landmarks.

Features:
- Eye Aspect Ratio (EAR)
- Blink detection and rate
- Gaze direction and stability
- Motion energy
"""

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# MediaPipe Face Mesh Landmark Indices
# =============================================================================

# Left eye landmarks (6 points for EAR calculation)
# Order: outer corner, upper1, upper2, inner corner, lower1, lower2
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# Right eye landmarks (6 points for EAR calculation)
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Iris landmarks (MediaPipe provides 5 points per iris)
# Center point is the first one in each group
LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]

# Eye boundary landmarks for gaze normalization
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374


# =============================================================================
# Configuration Constants
# =============================================================================

# Blink detection thresholds (hysteresis)
EAR_THRESHOLD_CLOSE = 0.20  # Below this = eyes closing
EAR_THRESHOLD_OPEN = 0.25   # Above this = eyes open

# Rolling window sizes
BLINK_RATE_WINDOW_SEC = 60.0  # 60-second window for blink rate
GAZE_STABILITY_WINDOW = 30    # Frames for gaze variance
MOTION_ENERGY_WINDOW = 30     # Frames for motion average

# Minimum valid values
MIN_VALID_LANDMARKS = 478     # MediaPipe face mesh has 478 landmarks


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class BlinkState:
    """Tracks blink detection state with hysteresis."""
    is_closed: bool = False
    close_start_time: float = 0.0
    blink_count: int = 0
    blink_timestamps: deque = field(default_factory=lambda: deque(maxlen=1000))
    last_blink_duration: float = 0.0


@dataclass
class GazeState:
    """Tracks gaze direction and stability."""
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    history_x: deque = field(default_factory=lambda: deque(maxlen=GAZE_STABILITY_WINDOW))
    history_y: deque = field(default_factory=lambda: deque(maxlen=GAZE_STABILITY_WINDOW))


@dataclass
class MotionState:
    """Tracks frame-to-frame motion energy."""
    prev_landmarks: Optional[list[tuple[float, float]]] = None
    energy_history: deque = field(default_factory=lambda: deque(maxlen=MOTION_ENERGY_WINDOW))


# =============================================================================
# Helper Functions
# =============================================================================

def euclidean_distance(p1, p2) -> float:
    """Calculate 2D Euclidean distance between two landmarks."""
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    return math.sqrt(dx * dx + dy * dy)


def compute_ear(eye_landmarks: list) -> float:
    """
    Compute Eye Aspect Ratio (EAR) using the standard 6-point formula.
    
    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
    
    Where:
        p1 = outer corner, p4 = inner corner (horizontal)
        p2, p3 = upper eyelid, p5, p6 = lower eyelid (vertical)
    
    Args:
        eye_landmarks: List of 6 landmark points [p1, p2, p3, p4, p5, p6]
    
    Returns:
        EAR value (typically 0.1-0.4 for open eyes)
    """
    if len(eye_landmarks) != 6:
        return 0.0
    
    p1, p2, p3, p4, p5, p6 = eye_landmarks
    
    # Vertical distances
    vertical1 = euclidean_distance(p2, p6)  # Upper to lower (outer side)
    vertical2 = euclidean_distance(p3, p5)  # Upper to lower (inner side)
    
    # Horizontal distance
    horizontal = euclidean_distance(p1, p4)  # Outer to inner corner
    
    if horizontal < 1e-6:
        return 0.0
    
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


def safe_float(value: float) -> float:
    """Ensure value is a valid float (not NaN or Inf)."""
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return value


def compute_variance(values: deque) -> float:
    """Compute variance of a deque of values."""
    if len(values) < 2:
        return 0.0
    
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n
    return variance


# =============================================================================
# Feature Extractor Class
# =============================================================================

class FeatureExtractor:
    """
    Real-time feature extractor for face landmarks.
    
    Extracts:
    - Eye Aspect Ratio (EAR) for left, right, and average
    - Blink count and rate (blinks per minute)
    - Gaze direction (normalized x, y)
    - Gaze stability (rolling variance)
    - Motion energy (frame-to-frame displacement)
    """

    def __init__(self):
        self._blink_state = BlinkState()
        self._gaze_state = GazeState()
        self._motion_state = MotionState()
        self._last_print_time = 0.0

    def reset(self) -> None:
        """Reset all internal state."""
        self._blink_state = BlinkState()
        self._gaze_state = GazeState()
        self._motion_state = MotionState()
        self._last_print_time = 0.0

    def _extract_eye_landmarks(self, landmarks: list, indices: list) -> list:
        """Extract landmark points for given indices."""
        try:
            return [landmarks[i] for i in indices]
        except (IndexError, TypeError):
            return []

    def _compute_ear_features(self, landmarks: list) -> tuple[float, float, float]:
        """Compute EAR for both eyes and average."""
        left_eye = self._extract_eye_landmarks(landmarks, LEFT_EYE_INDICES)
        right_eye = self._extract_eye_landmarks(landmarks, RIGHT_EYE_INDICES)
        
        ear_left = compute_ear(left_eye)
        ear_right = compute_ear(right_eye)
        
        # Average EAR (handles case where one eye might be occluded)
        if ear_left > 0 and ear_right > 0:
            ear_avg = (ear_left + ear_right) / 2.0
        elif ear_left > 0:
            ear_avg = ear_left
        elif ear_right > 0:
            ear_avg = ear_right
        else:
            ear_avg = 0.0
        
        return safe_float(ear_left), safe_float(ear_right), safe_float(ear_avg)

    def _update_blink_detection(self, ear_avg: float, timestamp: float) -> None:
        """
        Update blink detection using hysteresis.
        
        State machine:
        - OPEN → CLOSED: When EAR drops below EAR_THRESHOLD_CLOSE
        - CLOSED → OPEN: When EAR rises above EAR_THRESHOLD_OPEN (blink completed)
        """
        state = self._blink_state
        
        if not state.is_closed:
            # Currently open, check if closing
            if ear_avg < EAR_THRESHOLD_CLOSE and ear_avg > 0:
                state.is_closed = True
                state.close_start_time = timestamp
        else:
            # Currently closed, check if opening
            if ear_avg > EAR_THRESHOLD_OPEN:
                state.is_closed = False
                state.blink_count += 1
                state.last_blink_duration = timestamp - state.close_start_time
                state.blink_timestamps.append(timestamp)

    def _compute_blink_rate(self, timestamp: float) -> float:
        """Compute blinks per minute over rolling 60-second window."""
        state = self._blink_state
        
        # Remove old blinks outside the window
        cutoff_time = timestamp - BLINK_RATE_WINDOW_SEC
        while state.blink_timestamps and state.blink_timestamps[0] < cutoff_time:
            state.blink_timestamps.popleft()
        
        # Count blinks in window
        blinks_in_window = len(state.blink_timestamps)
        
        # Convert to blinks per minute
        blink_rate = (blinks_in_window / BLINK_RATE_WINDOW_SEC) * 60.0
        
        return safe_float(blink_rate)

    def _compute_gaze_direction(self, landmarks: list) -> tuple[float, float]:
        """
        Compute normalized gaze direction for both eyes.
        
        Returns gaze_x, gaze_y where:
        - gaze_x: -1.0 (looking left) to +1.0 (looking right)
        - gaze_y: -1.0 (looking up) to +1.0 (looking down)
        """
        try:
            # Get iris centers
            left_iris = landmarks[LEFT_IRIS_INDICES[0]]
            right_iris = landmarks[RIGHT_IRIS_INDICES[0]]
            
            # Get eye boundaries for left eye
            left_inner = landmarks[LEFT_EYE_INNER]
            left_outer = landmarks[LEFT_EYE_OUTER]
            left_top = landmarks[LEFT_EYE_TOP]
            left_bottom = landmarks[LEFT_EYE_BOTTOM]
            
            # Get eye boundaries for right eye
            right_inner = landmarks[RIGHT_EYE_INNER]
            right_outer = landmarks[RIGHT_EYE_OUTER]
            right_top = landmarks[RIGHT_EYE_TOP]
            right_bottom = landmarks[RIGHT_EYE_BOTTOM]
            
            # Compute normalized gaze for left eye
            left_width = abs(left_inner.x - left_outer.x)
            left_height = abs(left_top.y - left_bottom.y)
            left_center_x = (left_inner.x + left_outer.x) / 2
            left_center_y = (left_top.y + left_bottom.y) / 2
            
            if left_width > 1e-6 and left_height > 1e-6:
                left_gaze_x = (left_iris.x - left_center_x) / (left_width / 2)
                left_gaze_y = (left_iris.y - left_center_y) / (left_height / 2)
            else:
                left_gaze_x = left_gaze_y = 0.0
            
            # Compute normalized gaze for right eye
            right_width = abs(right_inner.x - right_outer.x)
            right_height = abs(right_top.y - right_bottom.y)
            right_center_x = (right_inner.x + right_outer.x) / 2
            right_center_y = (right_top.y + right_bottom.y) / 2
            
            if right_width > 1e-6 and right_height > 1e-6:
                right_gaze_x = (right_iris.x - right_center_x) / (right_width / 2)
                right_gaze_y = (right_iris.y - right_center_y) / (right_height / 2)
            else:
                right_gaze_x = right_gaze_y = 0.0
            
            # Average both eyes
            gaze_x = (left_gaze_x + right_gaze_x) / 2.0
            gaze_y = (left_gaze_y + right_gaze_y) / 2.0
            
            # Clamp to [-1, 1]
            gaze_x = max(-1.0, min(1.0, gaze_x))
            gaze_y = max(-1.0, min(1.0, gaze_y))
            
            return safe_float(gaze_x), safe_float(gaze_y)
            
        except (IndexError, TypeError, AttributeError):
            return 0.0, 0.0

    def _update_gaze_stability(self, gaze_x: float, gaze_y: float) -> float:
        """
        Compute gaze stability as inverse of rolling variance.
        
        Lower variance = more stable gaze.
        Returns variance of gaze magnitude.
        """
        state = self._gaze_state
        
        state.gaze_x = gaze_x
        state.gaze_y = gaze_y
        state.history_x.append(gaze_x)
        state.history_y.append(gaze_y)
        
        # Compute variance of gaze vector magnitude
        var_x = compute_variance(state.history_x)
        var_y = compute_variance(state.history_y)
        
        # Combined stability metric (total variance)
        stability = var_x + var_y
        
        return safe_float(stability)

    def _compute_motion_energy(self, landmarks: list) -> float:
        """
        Compute motion energy as mean frame-to-frame landmark displacement.
        
        Uses rolling average for smoothing.
        """
        state = self._motion_state
        
        # Extract current coordinates as a list of (x, y) tuples (deep copy)
        try:
            curr_coords = [(lm.x, lm.y) for lm in landmarks]
        except (AttributeError, TypeError):
            return 0.0
        
        if state.prev_landmarks is None:
            state.prev_landmarks = curr_coords
            return 0.0
        
        # Compute mean displacement across all landmarks
        total_displacement = 0.0
        count = 0
        
        try:
            for (curr_x, curr_y), (prev_x, prev_y) in zip(curr_coords, state.prev_landmarks):
                dx = curr_x - prev_x
                dy = curr_y - prev_y
                displacement = math.sqrt(dx * dx + dy * dy)
                total_displacement += displacement
                count += 1
        except (TypeError, ValueError):
            state.prev_landmarks = curr_coords
            return 0.0
        
        if count > 0:
            mean_displacement = total_displacement / count
        else:
            mean_displacement = 0.0
        
        # Store for rolling average
        state.energy_history.append(mean_displacement)
        state.prev_landmarks = curr_coords  # Store copy of coordinates
        
        # Compute rolling average
        if len(state.energy_history) > 0:
            motion_energy = sum(state.energy_history) / len(state.energy_history)
        else:
            motion_energy = 0.0
        
        return safe_float(motion_energy)

    def update(self, landmarks_2d: list, timestamp: float) -> dict:
        """
        Extract all features from face landmarks.
        
        Args:
            landmarks_2d: List of MediaPipe face landmarks
            timestamp: Current timestamp (time.time())
        
        Returns:
            Dictionary with all extracted features
        """
        # Default feature values (safe when face disappears)
        features = {
            "ear_left": 0.0,
            "ear_right": 0.0,
            "ear_avg": 0.0,
            "blink_count": self._blink_state.blink_count,
            "blink_rate": 0.0,
            "gaze_x": 0.0,
            "gaze_y": 0.0,
            "gaze_stability": 0.0,
            "motion_energy": 0.0,
        }
        
        # Validate landmarks
        if landmarks_2d is None or len(landmarks_2d) < MIN_VALID_LANDMARKS:
            return features
        
        # Extract EAR features
        ear_left, ear_right, ear_avg = self._compute_ear_features(landmarks_2d)
        features["ear_left"] = ear_left
        features["ear_right"] = ear_right
        features["ear_avg"] = ear_avg
        
        # Update blink detection
        self._update_blink_detection(ear_avg, timestamp)
        features["blink_count"] = self._blink_state.blink_count
        
        # Compute blink rate
        features["blink_rate"] = self._compute_blink_rate(timestamp)
        
        # Compute gaze direction
        gaze_x, gaze_y = self._compute_gaze_direction(landmarks_2d)
        features["gaze_x"] = gaze_x
        features["gaze_y"] = gaze_y
        
        # Compute gaze stability
        features["gaze_stability"] = self._update_gaze_stability(gaze_x, gaze_y)
        
        # Compute motion energy
        features["motion_energy"] = self._compute_motion_energy(landmarks_2d)
        
        # Debug printing disabled for performance
        # Uncomment below for debugging:
        # if timestamp - self._last_print_time >= 1.0:
        #     self._print_features(features)
        #     self._last_print_time = timestamp
        
        return features

    def _print_features(self, features: dict) -> None:
        """Print feature values for validation (temporary)."""
        print(
            f"EAR: L={features['ear_left']:.3f} R={features['ear_right']:.3f} "
            f"Avg={features['ear_avg']:.3f} | "
            f"Blinks: {features['blink_count']} ({features['blink_rate']:.1f}/min) | "
            f"Gaze: ({features['gaze_x']:+.2f}, {features['gaze_y']:+.2f}) "
            f"Stab={features['gaze_stability']:.4f} | "
            f"Motion={features['motion_energy']:.5f}"
        )
