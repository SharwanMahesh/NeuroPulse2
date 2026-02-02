"""
NeuroPulse Adaptive Recommender - Phase 5
Decides when and what to recommend based on cognitive state.

Features:
- Global and per-type cooldowns
- Escalation based on state persistence
- Confidence-based filtering
- Safe, non-spamming recommendations
"""

import random
import time
from dataclasses import dataclass
from typing import Optional

from app.recommendations.policies import (
    Priority,
    Recommendation,
    get_recommendations_for_state,
)
from app.recommendations.history import RecommendationHistory


# =============================================================================
# Configuration
# =============================================================================

# Minimum confidence to issue any recommendation
MIN_CONFIDENCE_THRESHOLD = 0.6

# Global cooldown between any recommendations (seconds)
GLOBAL_COOLDOWN = 30  # 30 seconds (reduced for better responsiveness)

# Per-type cooldown (don't repeat same recommendation too soon)
PER_TYPE_COOLDOWN = 180  # 3 minutes

# State persistence thresholds for escalation (seconds)
ESCALATION_THRESHOLDS = {
    1: 0,      # Tier 1: Immediate (if state detected)
    2: 120,    # Tier 2: After 2 minutes of persistence
    3: 300,    # Tier 3: After 5 minutes of persistence
}

# Minimum persistence before any recommendation (avoid transient states)
MIN_STATE_PERSISTENCE = 10  # seconds

# NORMAL state has much longer cooldown (wellness tips are rare)
NORMAL_STATE_COOLDOWN = 300  # 5 minutes

# Alert states (OVERLOADED/FATIGUED) bypass NORMAL wellness tip cooldown
# This ensures critical recommendations aren't blocked by wellness tips


# =============================================================================
# Result Data Structure
# =============================================================================

@dataclass
class RecommendationResult:
    """
    Result of recommendation decision.
    
    Attributes:
        recommendation: The recommendation to show, or None
        explanation: Why this decision was made
        should_display: Whether to actually show this to user
    """
    recommendation: Optional[Recommendation]
    explanation: str
    should_display: bool


# =============================================================================
# Adaptive Recommender
# =============================================================================

class AdaptiveRecommender:
    """
    Decides when and what to recommend based on cognitive state.
    
    Uses:
    - Cooldowns to prevent spam
    - Escalation for persistent states
    - Confidence filtering for safety
    """

    def __init__(
        self,
        global_cooldown: float = GLOBAL_COOLDOWN,
        per_type_cooldown: float = PER_TYPE_COOLDOWN,
        min_confidence: float = MIN_CONFIDENCE_THRESHOLD,
    ):
        """
        Initialize the recommender.
        
        Args:
            global_cooldown: Minimum seconds between any recommendations
            per_type_cooldown: Minimum seconds before repeating same recommendation
            min_confidence: Minimum confidence to issue recommendations
        """
        self._global_cooldown = global_cooldown
        self._per_type_cooldown = per_type_cooldown
        self._min_confidence = min_confidence
        self._history = RecommendationHistory()
        
        # Track last recommendation for explanation
        self._last_result: Optional[RecommendationResult] = None

    def update(
        self,
        state: str,
        confidence: float,
        timestamp: Optional[float] = None,
    ) -> RecommendationResult:
        """
        Process a new cognitive state and decide on recommendation.
        
        Args:
            state: Current cognitive state (FOCUSED/NORMAL/OVERLOADED/FATIGUED)
            confidence: Classification confidence (0-1)
            timestamp: Optional timestamp (defaults to now)
        
        Returns:
            RecommendationResult with recommendation or None
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Record state for persistence tracking
        self._history.record_state(state)
        
        # Safety check: Low confidence → do nothing
        if confidence < self._min_confidence:
            return RecommendationResult(
                recommendation=None,
                explanation=f"Confidence too low ({confidence:.1%} < {self._min_confidence:.0%})",
                should_display=False,
            )
        
        # FOCUSED state → never recommend (don't interrupt flow)
        if state == "FOCUSED":
            return RecommendationResult(
                recommendation=None,
                explanation="User is focused - no interruption",
                should_display=False,
            )
        
        # Check global cooldown
        time_since_last = self._history.time_since_last_recommendation()
        if time_since_last < self._global_cooldown:
            remaining = self._global_cooldown - time_since_last
            return RecommendationResult(
                recommendation=None,
                explanation=f"Global cooldown active ({remaining:.0f}s remaining)",
                should_display=False,
            )
        
        # NORMAL state has special handling (rare wellness tips)
        if state == "NORMAL":
            return self._handle_normal_state(confidence)
        
        # OVERLOADED or FATIGUED: Check persistence and escalate
        return self._handle_alert_state(state, confidence)

    def _handle_normal_state(self, confidence: float) -> RecommendationResult:
        """Handle NORMAL state (occasional wellness tips)."""
        # Much longer cooldown for normal state
        time_since_last = self._history.time_since_last_recommendation()
        if time_since_last < NORMAL_STATE_COOLDOWN:
            return RecommendationResult(
                recommendation=None,
                explanation="Normal state - wellness tip cooldown active",
                should_display=False,
            )
        
        # Don't show wellness tips in the first 60 seconds after calibration
        # This prevents blocking alert recommendations
        if len(self._history._state_events) < 60:
            return RecommendationResult(
                recommendation=None,
                explanation="Normal state - waiting for stable baseline",
                should_display=False,
            )
        
        # Random chance to skip (don't annoy with too many tips)
        if random.random() > 0.1:  # 10% chance to show
            return RecommendationResult(
                recommendation=None,
                explanation="Normal state - randomly skipped wellness tip",
                should_display=False,
            )
        
        # Get tier 1 recommendations only
        recommendations = get_recommendations_for_state("NORMAL", escalation_tier=1)
        if not recommendations:
            return RecommendationResult(
                recommendation=None,
                explanation="No recommendations available for NORMAL",
                should_display=False,
            )
        
        # Pick a random one that isn't on per-type cooldown
        available = self._filter_by_cooldown(recommendations)
        if not available:
            return RecommendationResult(
                recommendation=None,
                explanation="All NORMAL recommendations on cooldown",
                should_display=False,
            )
        
        recommendation = random.choice(available)
        self._record_and_return(recommendation, "NORMAL")
        
        return RecommendationResult(
            recommendation=recommendation,
            explanation="Wellness tip for normal operation",
            should_display=True,
        )

    def _handle_alert_state(
        self,
        state: str,
        confidence: float,
    ) -> RecommendationResult:
        """Handle OVERLOADED or FATIGUED states with escalation."""
        # Check persistence duration
        persistence = self._history.get_state_persistence_duration(state)
        
        if persistence < MIN_STATE_PERSISTENCE:
            return RecommendationResult(
                recommendation=None,
                explanation=f"State {state} too brief ({persistence:.0f}s < {MIN_STATE_PERSISTENCE}s)",
                should_display=False,
            )
        
        # Determine escalation tier based on persistence
        tier = self._determine_escalation_tier(persistence)
        
        # Get recommendations for this tier (and lower)
        recommendations = []
        for t in range(1, tier + 1):
            recommendations.extend(get_recommendations_for_state(state, escalation_tier=t))
        
        if not recommendations:
            return RecommendationResult(
                recommendation=None,
                explanation=f"No recommendations available for {state}",
                should_display=False,
            )
        
        # Filter by per-type cooldown
        available = self._filter_by_cooldown(recommendations)
        if not available:
            return RecommendationResult(
                recommendation=None,
                explanation=f"All {state} recommendations on cooldown",
                should_display=False,
            )
        
        # Prefer higher tier recommendations if available
        available.sort(key=lambda r: r.escalation_tier, reverse=True)
        recommendation = available[0]
        
        self._record_and_return(recommendation, state)
        
        tier_label = ["", "mild", "moderate", "urgent"][recommendation.escalation_tier]
        return RecommendationResult(
            recommendation=recommendation,
            explanation=f"{state} for {persistence:.0f}s - {tier_label} recommendation (tier {recommendation.escalation_tier})",
            should_display=True,
        )

    def _determine_escalation_tier(self, persistence: float) -> int:
        """Determine which escalation tier to use based on persistence."""
        tier = 1
        for t, threshold in ESCALATION_THRESHOLDS.items():
            if persistence >= threshold:
                tier = t
        return tier

    def _filter_by_cooldown(
        self,
        recommendations: list[Recommendation],
    ) -> list[Recommendation]:
        """Filter out recommendations that are on per-type cooldown."""
        return [
            r for r in recommendations
            if self._history.time_since_type(r.id) >= self._per_type_cooldown
        ]

    def _record_and_return(self, recommendation: Recommendation, state: str) -> None:
        """Record the recommendation in history."""
        self._history.record_recommendation(
            recommendation_id=recommendation.id,
            state=state,
            escalation_tier=recommendation.escalation_tier,
        )

    def get_history(self) -> RecommendationHistory:
        """Get the recommendation history."""
        return self._history

    def get_stats(self) -> dict:
        """Get recommender statistics."""
        return {
            "total_recommendations": len(self._history._recommendations),
            "recommendations_last_5min": self._history.get_recommendation_count(300),
            "acceptance_rate": self._history.get_acceptance_rate(),
            "time_since_last": self._history.time_since_last_recommendation(),
        }

    def reset(self) -> None:
        """Reset all history (for testing)."""
        self._history.clear()


# =============================================================================
# Console Output Helper
# =============================================================================

def print_recommendation(result: RecommendationResult) -> None:
    """
    Print a recommendation to console (temporary output).
    
    Args:
        result: The recommendation result to display
    """
    if not result.should_display or result.recommendation is None:
        return
    
    rec = result.recommendation
    priority_symbols = {
        Priority.LOW: "💡",
        Priority.MEDIUM: "⚠️",
        Priority.HIGH: "🚨",
    }
    
    symbol = priority_symbols.get(rec.priority, "📢")
    
    print()
    print("=" * 60)
    print(f"{symbol} RECOMMENDATION [{rec.priority.value}]")
    print("-" * 60)
    print(f"  {rec.message}")
    print(f"  Suggested duration: {rec.suggested_duration}s")
    print(f"  Reason: {result.explanation}")
    print("=" * 60)
    print()
