"""
NeuroPulse Hybrid Classifier - Phase 4B
Combines ML predictions with rule-based fallback for robust classification.

Strategy:
- Use ML prediction when confidence is high
- Fall back to rule-based classification when ML is uncertain
- Always provide explainable decisions
- Apply temporal smoothing to prevent rapid state changes
"""

from dataclasses import dataclass
from typing import Optional
from collections import deque

from app.classifier.rules import RuleBasedClassifier
from app.classifier.ml_model import MLClassifier


# =============================================================================
# Configuration
# =============================================================================

# Minimum confidence threshold to trust ML prediction
DEFAULT_CONFIDENCE_THRESHOLD = 0.85  # Raised from 0.70 to reduce ML volatility

# Minimum confidence for high-stakes states (FATIGUED)
FATIGUED_CONFIDENCE_THRESHOLD = 0.90

# State smoothing: require N consecutive same-state predictions before switching
# This prevents rapid oscillation between states
STATE_SMOOTHING_WINDOW = 5

# Disable ML predictions entirely (rules only mode for stability)
# Set to True to use only rule-based classification
RULES_ONLY_MODE = False  # ML enabled


# =============================================================================
# Result Data Class
# =============================================================================

@dataclass
class ClassificationResult:
    """Result of hybrid classification."""
    state: str
    source: str  # "ML" or "RULE"
    confidence: float
    explanation: str
    ml_probabilities: Optional[dict] = None


# =============================================================================
# Hybrid Classifier
# =============================================================================

class HybridClassifier:
    """
    Hybrid classifier combining ML and rule-based approaches.
    
    Decision logic:
    1. Get ML prediction with confidence
    2. If confidence >= threshold: use ML result
    3. Otherwise: use rule-based result
    4. Special handling for FATIGUED (higher threshold for safety)
    5. Apply temporal smoothing to prevent rapid state oscillation
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        auto_train: bool = True,
        smoothing_window: int = STATE_SMOOTHING_WINDOW,
    ):
        """
        Initialize the hybrid classifier.
        
        Args:
            confidence_threshold: Minimum confidence to trust ML
            auto_train: Whether to train ML model on initialization
            smoothing_window: Number of consecutive same-state predictions required to switch
        """
        self._confidence_threshold = confidence_threshold
        self._rule_classifier = RuleBasedClassifier()
        self._ml_classifier = MLClassifier()
        
        # State smoothing
        self._smoothing_window = smoothing_window
        self._state_history: deque = deque(maxlen=smoothing_window)
        self._current_stable_state = "NORMAL"  # Start with NORMAL
        
        if auto_train:
            self._ml_classifier.train()

    def classify(self, features: dict) -> ClassificationResult:
        """
        Classify cognitive state using hybrid approach.
        
        Args:
            features: Dictionary of normalized feature z-scores
        
        Returns:
            ClassificationResult with state, source, confidence, and explanation
        """
        # Get rule-based prediction (always needed)
        rule_state, rule_explanation = self._rule_classifier.classify(features)
        
        # In rules-only mode, skip ML entirely
        if RULES_ONLY_MODE:
            raw_state = rule_state
            smoothed_state = self._apply_smoothing(raw_state)
            return ClassificationResult(
                state=smoothed_state,
                source="RULE",
                confidence=1.0,  # Rules have implicit 100% confidence
                explanation=rule_explanation,
                ml_probabilities=None,
            )
        
        # Get ML prediction with probabilities in single call (efficient)
        ml_state, ml_confidence, ml_proba = self._ml_classifier.predict_with_proba(features)
        
        # Determine which prediction to use (raw, before smoothing)
        use_ml = self._should_use_ml(ml_state, ml_confidence, rule_state)
        raw_state = ml_state if use_ml else rule_state
        source = "ML" if use_ml else "RULE"
        
        # Apply temporal smoothing
        smoothed_state = self._apply_smoothing(raw_state)
        
        if use_ml:
            explanation = (
                f"ML prediction: {raw_state} (confidence: {ml_confidence:.1%}). "
                f"Rule-based would predict: {rule_state}"
            )
        else:
            if ml_confidence < self._confidence_threshold:
                explanation = (
                    f"Rule-based: {rule_explanation}. "
                    f"ML uncertain ({ml_confidence:.1%} < {self._confidence_threshold:.1%})"
                )
            else:
                explanation = (
                    f"Rule-based: {rule_explanation}. "
                    f"ML suggested {ml_state} but rules override for safety."
                )
        
        return ClassificationResult(
            state=smoothed_state,
            source=source,
            confidence=ml_confidence,
            explanation=explanation,
            ml_probabilities=ml_proba,
        )

    def _apply_smoothing(self, raw_state: str) -> str:
        """
        Apply temporal smoothing to prevent rapid state oscillation.
        
        Only switch to a new state if it's been predicted consistently
        for the last N frames (smoothing_window).
        
        Args:
            raw_state: The raw predicted state (before smoothing)
        
        Returns:
            The smoothed state (may be same as previous if not enough consistency)
        """
        # Add to history
        self._state_history.append(raw_state)
        
        # If history is not full yet, return current stable state
        if len(self._state_history) < self._smoothing_window:
            return self._current_stable_state
        
        # Check if all recent predictions agree
        if all(s == raw_state for s in self._state_history):
            # Consistent predictions - allow state change
            self._current_stable_state = raw_state
        
        return self._current_stable_state

    def _should_use_ml(
        self,
        ml_state: str,
        ml_confidence: float,
        rule_state: str,
    ) -> bool:
        """
        Determine whether to use ML prediction or fall back to rules.
        
        Conservative approach: prefer rules for stability.
        Only use ML when it agrees with rules OR has very high confidence.
        
        Args:
            ml_state: ML predicted state
            ml_confidence: ML prediction confidence
            rule_state: Rule-based predicted state
        
        Returns:
            True if ML should be used, False for rule-based
        """
        # If ML is uncertain, use rules
        if ml_confidence < self._confidence_threshold:
            return False
        
        # For FATIGUED predictions, require higher confidence (safety critical)
        if ml_state == "FATIGUED" and ml_confidence < FATIGUED_CONFIDENCE_THRESHOLD:
            return False
        
        # If both agree, prefer ML (has confidence score)
        if ml_state == rule_state:
            return True
        
        # ML disagrees with rules - only trust ML if EXTREMELY confident
        # This prevents the ML/Rule oscillation problem
        if ml_confidence >= 0.95:
            return True
        
        # Otherwise, prefer rules (more explainable)
        return False

    def get_rule_classifier(self) -> RuleBasedClassifier:
        """Get the underlying rule-based classifier."""
        return self._rule_classifier

    def get_ml_classifier(self) -> MLClassifier:
        """Get the underlying ML classifier."""
        return self._ml_classifier

    def get_confidence_threshold(self) -> float:
        """Get the current confidence threshold."""
        return self._confidence_threshold

    def set_confidence_threshold(self, threshold: float) -> None:
        """Set the confidence threshold."""
        self._confidence_threshold = max(0.0, min(1.0, threshold))

    def get_feature_importance(self) -> dict:
        """Get ML feature importance scores."""
        return self._ml_classifier.get_feature_importance()
