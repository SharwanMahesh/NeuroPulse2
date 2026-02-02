"""
NeuroPulse Recommendation Policies - Phase 5
Maps cognitive states to actionable recommendations.

Each state (except FOCUSED) has a tiered set of recommendations
that can escalate based on persistence.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


# =============================================================================
# Priority Levels
# =============================================================================

class Priority(Enum):
    """Recommendation priority/urgency levels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"

    def __lt__(self, other: "Priority") -> bool:
        order = {Priority.LOW: 0, Priority.MEDIUM: 1, Priority.HIGH: 2}
        return order[self] < order[other]

    def __le__(self, other: "Priority") -> bool:
        return self == other or self < other


# =============================================================================
# Recommendation Data Structure
# =============================================================================

@dataclass(frozen=True)
class Recommendation:
    """
    A single recommendation to show the user.
    
    Attributes:
        id: Unique identifier for this recommendation type
        message: Human-readable recommendation text
        priority: Urgency level (LOW/MEDIUM/HIGH)
        suggested_duration: How long the user should follow this (seconds)
        escalation_tier: Which tier this belongs to (1=mild, 2=moderate, 3=urgent)
    """
    id: str
    message: str
    priority: Priority
    suggested_duration: int  # seconds
    escalation_tier: int = 1


# =============================================================================
# State-to-Recommendation Mappings
# =============================================================================

# OVERLOADED state recommendations (cognitive overload detected)
OVERLOADED_RECOMMENDATIONS = [
    # Tier 1: Mild suggestions
    Recommendation(
        id="overload_breathe",
        message="You seem busy. Consider taking 3 deep breaths.",
        priority=Priority.LOW,
        suggested_duration=30,
        escalation_tier=1,
    ),
    Recommendation(
        id="overload_pause",
        message="High cognitive load detected. A short pause may help.",
        priority=Priority.LOW,
        suggested_duration=60,
        escalation_tier=1,
    ),
    # Tier 2: Moderate suggestions
    Recommendation(
        id="overload_break_short",
        message="Consider a 2-minute break to reset your focus.",
        priority=Priority.MEDIUM,
        suggested_duration=120,
        escalation_tier=2,
    ),
    Recommendation(
        id="overload_simplify",
        message="Try breaking your current task into smaller steps.",
        priority=Priority.MEDIUM,
        suggested_duration=300,
        escalation_tier=2,
    ),
    # Tier 3: Urgent suggestions
    Recommendation(
        id="overload_break_long",
        message="Persistent overload detected. Take a 5-minute break now.",
        priority=Priority.HIGH,
        suggested_duration=300,
        escalation_tier=3,
    ),
    Recommendation(
        id="overload_switch_task",
        message="Consider switching to a less demanding task.",
        priority=Priority.HIGH,
        suggested_duration=600,
        escalation_tier=3,
    ),
]

# FATIGUED state recommendations (low alertness detected)
FATIGUED_RECOMMENDATIONS = [
    # Tier 1: Mild suggestions
    Recommendation(
        id="fatigue_stretch",
        message="Feeling tired? A quick stretch might help.",
        priority=Priority.LOW,
        suggested_duration=60,
        escalation_tier=1,
    ),
    Recommendation(
        id="fatigue_water",
        message="Stay hydrated - consider getting some water.",
        priority=Priority.LOW,
        suggested_duration=30,
        escalation_tier=1,
    ),
    # Tier 2: Moderate suggestions
    Recommendation(
        id="fatigue_walk",
        message="Low alertness detected. A short walk may re-energize you.",
        priority=Priority.MEDIUM,
        suggested_duration=180,
        escalation_tier=2,
    ),
    Recommendation(
        id="fatigue_break",
        message="Your eyes look tired. Rest them for 2 minutes.",
        priority=Priority.MEDIUM,
        suggested_duration=120,
        escalation_tier=2,
    ),
    # Tier 3: Urgent suggestions
    Recommendation(
        id="fatigue_rest",
        message="Significant fatigue detected. Take a proper break.",
        priority=Priority.HIGH,
        suggested_duration=600,
        escalation_tier=3,
    ),
    Recommendation(
        id="fatigue_stop",
        message="You appear very fatigued. Consider stopping for today.",
        priority=Priority.HIGH,
        suggested_duration=1800,
        escalation_tier=3,
    ),
]

# NORMAL state recommendations (occasional wellness tips)
NORMAL_RECOMMENDATIONS = [
    Recommendation(
        id="normal_posture",
        message="Quick posture check - are you sitting comfortably?",
        priority=Priority.LOW,
        suggested_duration=10,
        escalation_tier=1,
    ),
    Recommendation(
        id="normal_blink",
        message="Remember to blink regularly to prevent eye strain.",
        priority=Priority.LOW,
        suggested_duration=5,
        escalation_tier=1,
    ),
]


# =============================================================================
# Main Policy Mapping
# =============================================================================

POLICIES: dict[str, list[Recommendation]] = {
    "FOCUSED": [],  # Never interrupt focused state
    "NORMAL": NORMAL_RECOMMENDATIONS,
    "OVERLOADED": OVERLOADED_RECOMMENDATIONS,
    "FATIGUED": FATIGUED_RECOMMENDATIONS,
}


def get_recommendations_for_state(
    state: str,
    escalation_tier: Optional[int] = None,
) -> list[Recommendation]:
    """
    Get recommendations for a cognitive state.
    
    Args:
        state: The cognitive state (FOCUSED/NORMAL/OVERLOADED/FATIGUED)
        escalation_tier: Filter to specific tier (1, 2, or 3). None = all tiers.
    
    Returns:
        List of applicable recommendations
    """
    recommendations = POLICIES.get(state, [])
    
    if escalation_tier is not None:
        recommendations = [r for r in recommendations if r.escalation_tier == escalation_tier]
    
    return recommendations


def get_recommendation_by_id(rec_id: str) -> Optional[Recommendation]:
    """Look up a recommendation by its ID."""
    for recs in POLICIES.values():
        for rec in recs:
            if rec.id == rec_id:
                return rec
    return None
