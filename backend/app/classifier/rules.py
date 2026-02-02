"""
NeuroPulse Rule-Based Classifier - Phase 4A
Explainable cognitive state classification using normalized features.

States:
- FOCUSED: High attention, stable gaze, normal blink rate
- NORMAL: Baseline behavior, no anomalies
- OVERLOADED: High cognitive load, increased blink rate, unstable gaze
- FATIGUED: Low alertness, droopy eyes, slow blinks

All thresholds are in z-score units (standard deviations from baseline).
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional


# =============================================================================
# Cognitive States
# =============================================================================

class CognitiveState(Enum):
    """Possible cognitive states."""
    FOCUSED = "FOCUSED"
    NORMAL = "NORMAL"
    OVERLOADED = "OVERLOADED"
    FATIGUED = "FATIGUED"


# =============================================================================
# Thresholds (in z-score units)
# =============================================================================

@dataclass(frozen=True)
class Thresholds:
    """
    Classification thresholds in z-score units.
    
    Positive z-score = above baseline mean
    Negative z-score = below baseline mean
    
    These values are based on literature and empirical observations:
    - EAR drops significantly during fatigue (droopy eyes)
    - Blink rate increases under cognitive load
    - Gaze becomes unstable under stress/overload
    - Motion increases with restlessness
    """
    
    # FATIGUED detection
    # EAR significantly below baseline indicates droopy/closing eyes
    EAR_FATIGUE_THRESHOLD: float = -1.5  # 1.5 std below baseline
    
    # Blink rate drops during fatigue (slower, longer blinks)
    BLINK_RATE_FATIGUE_LOW: float = -1.0  # Below baseline
    
    # OVERLOADED detection
    # Blink rate increases under cognitive load
    BLINK_RATE_OVERLOAD_HIGH: float = 2.0  # 2.0 std above baseline (was 1.5)
    
    # Gaze becomes unstable (high variance) under overload
    GAZE_INSTABILITY_OVERLOAD: float = 2.0  # 2.0 std above baseline (was 1.5)
    
    # Motion increases with restlessness/stress
    MOTION_OVERLOAD: float = 2.0  # 2.0 std above baseline (was 1.5)
    
    # FOCUSED detection
    # Gaze is very stable (low variance)
    GAZE_STABILITY_FOCUSED: float = -0.5  # Below baseline variance
    
    # Motion is low (still, concentrated)
    MOTION_FOCUSED_LOW: float = -0.5  # Below baseline
    
    # EAR is normal or slightly elevated (alert)
    EAR_FOCUSED_MIN: float = -0.5  # Not droopy
    
    # Blink rate is normal
    BLINK_RATE_NORMAL_LOW: float = -1.0
    BLINK_RATE_NORMAL_HIGH: float = 1.0


# Default thresholds instance
THRESHOLDS = Thresholds()


# =============================================================================
# Rule-Based Classifier
# =============================================================================

class RuleBasedClassifier:
    """
    Rule-based cognitive state classifier using normalized features.
    
    Classification logic:
    1. Check for FATIGUED first (safety priority)
    2. Check for OVERLOADED
    3. Check for FOCUSED
    4. Default to NORMAL
    """

    def __init__(self, thresholds: Optional[Thresholds] = None):
        """
        Initialize the classifier.
        
        Args:
            thresholds: Custom thresholds, or use defaults
        """
        self._thresholds = thresholds or THRESHOLDS

    def classify(self, features: dict) -> tuple[str, str]:
        """
        Classify cognitive state based on normalized features.
        
        Args:
            features: Dictionary of z-score normalized features
                - ear_avg: Eye Aspect Ratio (negative = droopy)
                - blink_rate: Blinks per minute
                - gaze_stability: Gaze variance (positive = unstable)
                - motion_energy: Head motion
        
        Returns:
            Tuple of (state_name, explanation)
        """
        # Extract features with safe defaults
        ear = self._safe_get(features, "ear_avg", 0.0)
        blink = self._safe_get(features, "blink_rate", 0.0)
        gaze = self._safe_get(features, "gaze_stability", 0.0)
        motion = self._safe_get(features, "motion_energy", 0.0)
        
        t = self._thresholds
        
        # Priority 1: Check for FATIGUED (safety critical)
        # Droopy eyes (low EAR) is the primary indicator
        if ear < t.EAR_FATIGUE_THRESHOLD:
            explanation = (
                f"Low eye openness (EAR z={ear:.2f} < {t.EAR_FATIGUE_THRESHOLD})"
            )
            return CognitiveState.FATIGUED.value, explanation
        
        # Secondary fatigue: low EAR + low blink rate (prolonged closures)
        if ear < -1.0 and blink < t.BLINK_RATE_FATIGUE_LOW:
            explanation = (
                f"Reduced alertness: EAR z={ear:.2f}, "
                f"blink rate z={blink:.2f}"
            )
            return CognitiveState.FATIGUED.value, explanation
        
        # Priority 2: Check for OVERLOADED
        # High blink rate is a strong indicator of cognitive load
        if blink > t.BLINK_RATE_OVERLOAD_HIGH:
            explanation = (
                f"Elevated blink rate (z={blink:.2f} > {t.BLINK_RATE_OVERLOAD_HIGH})"
            )
            return CognitiveState.OVERLOADED.value, explanation
        
        # Unstable gaze + elevated motion indicates stress/overload
        if gaze > t.GAZE_INSTABILITY_OVERLOAD and motion > t.MOTION_OVERLOAD:
            explanation = (
                f"Gaze instability (z={gaze:.2f}) + "
                f"high motion (z={motion:.2f})"
            )
            return CognitiveState.OVERLOADED.value, explanation
        
        # High gaze instability alone (requires even higher threshold)
        if gaze > t.GAZE_INSTABILITY_OVERLOAD + 1.0:  # +1.0 for standalone (was +0.5)
            explanation = (
                f"High gaze instability (z={gaze:.2f})"
            )
            return CognitiveState.OVERLOADED.value, explanation
        
        # Priority 3: Check for FOCUSED
        # Stable gaze + low motion + normal EAR + normal blink rate
        is_gaze_stable = gaze < t.GAZE_STABILITY_FOCUSED
        is_motion_low = motion < t.MOTION_FOCUSED_LOW
        is_ear_alert = ear > t.EAR_FOCUSED_MIN
        is_blink_normal = (
            t.BLINK_RATE_NORMAL_LOW < blink < t.BLINK_RATE_NORMAL_HIGH
        )
        
        if is_gaze_stable and is_motion_low and is_ear_alert:
            explanation = (
                f"Stable gaze (z={gaze:.2f}), "
                f"low motion (z={motion:.2f}), "
                f"alert eyes (EAR z={ear:.2f})"
            )
            return CognitiveState.FOCUSED.value, explanation
        
        # Slightly relaxed focus detection: just stable gaze + alert eyes
        if is_gaze_stable and is_ear_alert and is_blink_normal:
            explanation = (
                f"Stable attention: gaze z={gaze:.2f}, "
                f"EAR z={ear:.2f}"
            )
            return CognitiveState.FOCUSED.value, explanation
        
        # Default: NORMAL
        explanation = (
            f"Baseline behavior: EAR z={ear:.2f}, "
            f"blink z={blink:.2f}, "
            f"gaze z={gaze:.2f}, "
            f"motion z={motion:.2f}"
        )
        return CognitiveState.NORMAL.value, explanation

    def _safe_get(self, features: dict, key: str, default: float) -> float:
        """Get feature value with NaN/Inf protection."""
        if features is None:
            return default
        
        value = features.get(key, default)
        
        if value is None or math.isnan(value) or math.isinf(value):
            return default
        
        return value
