"""
NeuroPulse Recommendation History - Phase 5
Tracks issued recommendations for cooldown and escalation logic.

All data is in-memory only (no disk persistence).
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# Configuration
# =============================================================================

# Maximum history entries to keep
MAX_HISTORY_SIZE = 100

# How long to track state persistence (seconds)
STATE_PERSISTENCE_WINDOW = 300  # 5 minutes


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class RecommendationRecord:
    """
    Record of a single issued recommendation.
    
    Attributes:
        recommendation_id: The ID of the recommendation
        state: The cognitive state that triggered it
        timestamp: When it was issued (Unix time)
        accepted: Whether the user accepted it (simulated)
        escalation_tier: Which tier this was
    """
    recommendation_id: str
    state: str
    timestamp: float
    escalation_tier: int
    accepted: bool = False  # Simulated for now


@dataclass
class StateEvent:
    """Record of a state observation for persistence tracking."""
    state: str
    timestamp: float


# =============================================================================
# Recommendation History Tracker
# =============================================================================

class RecommendationHistory:
    """
    Tracks recommendation history for cooldown and escalation logic.
    
    Maintains:
    - Recent recommendations issued
    - State persistence timeline
    - Acceptance tracking (simulated)
    """

    def __init__(self):
        """Initialize empty history."""
        # Recent recommendations
        self._recommendations: deque[RecommendationRecord] = deque(maxlen=MAX_HISTORY_SIZE)
        
        # State timeline for persistence tracking
        self._state_events: deque[StateEvent] = deque(maxlen=MAX_HISTORY_SIZE * 10)
        
        # Last recommendation time (global)
        self._last_recommendation_time: float = 0.0
        
        # Per-type last recommendation times
        self._last_type_times: dict[str, float] = {}

    def record_recommendation(
        self,
        recommendation_id: str,
        state: str,
        escalation_tier: int,
    ) -> None:
        """
        Record that a recommendation was issued.
        
        Args:
            recommendation_id: The recommendation's unique ID
            state: The state that triggered it
            escalation_tier: The escalation tier used
        """
        now = time.time()
        
        record = RecommendationRecord(
            recommendation_id=recommendation_id,
            state=state,
            timestamp=now,
            escalation_tier=escalation_tier,
            accepted=False,
        )
        
        self._recommendations.append(record)
        self._last_recommendation_time = now
        self._last_type_times[recommendation_id] = now

    def record_state(self, state: str) -> None:
        """
        Record a state observation for persistence tracking.
        
        Args:
            state: The observed cognitive state
        """
        self._state_events.append(StateEvent(
            state=state,
            timestamp=time.time(),
        ))

    def get_last_recommendation_time(self) -> float:
        """Get timestamp of most recent recommendation (any type)."""
        return self._last_recommendation_time

    def get_last_type_time(self, recommendation_id: str) -> float:
        """Get timestamp of most recent recommendation of specific type."""
        return self._last_type_times.get(recommendation_id, 0.0)

    def time_since_last_recommendation(self) -> float:
        """Get seconds since last recommendation was issued."""
        if self._last_recommendation_time == 0.0:
            return float("inf")
        return time.time() - self._last_recommendation_time

    def time_since_type(self, recommendation_id: str) -> float:
        """Get seconds since last recommendation of specific type."""
        last_time = self._last_type_times.get(recommendation_id, 0.0)
        if last_time == 0.0:
            return float("inf")
        return time.time() - last_time

    def get_state_persistence_duration(self, state: str) -> float:
        """
        Get how long the user has been in a specific state.
        
        Looks at recent state events and calculates consecutive
        time in the given state (with small gaps allowed).
        
        Args:
            state: The state to check
        
        Returns:
            Duration in seconds that user has been in this state
        """
        if not self._state_events:
            return 0.0
        
        now = time.time()
        cutoff = now - STATE_PERSISTENCE_WINDOW
        
        # Get recent events
        recent_events = [e for e in self._state_events if e.timestamp > cutoff]
        
        if not recent_events:
            return 0.0
        
        # Check if currently in the target state
        if recent_events[-1].state != state:
            return 0.0
        
        # Walk backwards to find when we entered this state
        first_in_state = recent_events[-1].timestamp
        
        for i in range(len(recent_events) - 2, -1, -1):
            event = recent_events[i]
            next_event = recent_events[i + 1]
            
            # Allow small gaps (< 5 seconds) in same state
            if event.state == state:
                gap = next_event.timestamp - event.timestamp
                if gap < 5.0:
                    first_in_state = event.timestamp
                else:
                    break
            else:
                break
        
        return now - first_in_state

    def get_escalation_history(self, state: str, window_seconds: float = 600) -> list[int]:
        """
        Get escalation tiers used for a state in recent window.
        
        Args:
            state: The cognitive state
            window_seconds: How far back to look
        
        Returns:
            List of escalation tiers used (most recent last)
        """
        cutoff = time.time() - window_seconds
        
        return [
            r.escalation_tier
            for r in self._recommendations
            if r.state == state and r.timestamp > cutoff
        ]

    def get_recommendation_count(self, window_seconds: float = 300) -> int:
        """Get number of recommendations issued in time window."""
        cutoff = time.time() - window_seconds
        return sum(1 for r in self._recommendations if r.timestamp > cutoff)

    def simulate_acceptance(self, recommendation_id: str) -> None:
        """
        Simulate that the user accepted a recommendation.
        
        This would be triggered by user action in a real implementation.
        """
        for record in reversed(self._recommendations):
            if record.recommendation_id == recommendation_id:
                # Can't modify frozen, but our dataclass isn't frozen
                record.accepted = True
                break

    def get_acceptance_rate(self, window_seconds: float = 3600) -> float:
        """
        Get recommendation acceptance rate in time window.
        
        Returns:
            Acceptance rate (0.0 to 1.0), or 0.5 if no data
        """
        cutoff = time.time() - window_seconds
        recent = [r for r in self._recommendations if r.timestamp > cutoff]
        
        if not recent:
            return 0.5  # Default neutral
        
        accepted = sum(1 for r in recent if r.accepted)
        return accepted / len(recent)

    def clear(self) -> None:
        """Clear all history (for testing)."""
        self._recommendations.clear()
        self._state_events.clear()
        self._last_recommendation_time = 0.0
        self._last_type_times.clear()
