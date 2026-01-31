"""
NeuroPulse State Machine - Phase 4A
Prevents state flickering with hysteresis.

Requires N consecutive frames of the same classification
before actually changing state.
"""

from collections import deque
from typing import Optional


# =============================================================================
# Configuration
# =============================================================================

# Default number of consecutive frames required to change state
DEFAULT_CONFIRMATION_FRAMES = 5

# Maximum history to keep (for debugging/analysis)
MAX_HISTORY_SIZE = 100


# =============================================================================
# State Machine
# =============================================================================

class StateMachine:
    """
    State machine with hysteresis to prevent flickering.
    
    Requires N consecutive frames of the same new state
    before transitioning from the current state.
    """

    def __init__(
        self,
        initial_state: str = "NORMAL",
        confirmation_frames: int = DEFAULT_CONFIRMATION_FRAMES,
    ):
        """
        Initialize the state machine.
        
        Args:
            initial_state: Starting state
            confirmation_frames: Number of consecutive frames required to change state
        """
        self._current_state = initial_state
        self._confirmation_frames = confirmation_frames
        
        # Pending state tracking
        self._pending_state: Optional[str] = None
        self._pending_count: int = 0
        
        # State change callback
        self._on_state_change: Optional[callable] = None
        
        # History for debugging
        self._history: deque = deque(maxlen=MAX_HISTORY_SIZE)
        self._state_change_count: int = 0

    def update(self, new_state: str) -> str:
        """
        Update state machine with new classification.
        
        Args:
            new_state: The newly classified state
        
        Returns:
            The current (potentially unchanged) state
        """
        # Record in history
        self._history.append(new_state)
        
        # If same as current state, reset pending
        if new_state == self._current_state:
            self._pending_state = None
            self._pending_count = 0
            return self._current_state
        
        # If same as pending state, increment counter
        if new_state == self._pending_state:
            self._pending_count += 1
            
            # Check if we've reached confirmation threshold
            if self._pending_count >= self._confirmation_frames:
                old_state = self._current_state
                self._current_state = new_state
                self._pending_state = None
                self._pending_count = 0
                self._state_change_count += 1
                
                # Trigger callback if set
                if self._on_state_change:
                    self._on_state_change(old_state, new_state)
                
                return self._current_state
        else:
            # New pending state, reset counter
            self._pending_state = new_state
            self._pending_count = 1
        
        return self._current_state

    def get_state(self) -> str:
        """Get the current confirmed state."""
        return self._current_state

    def get_pending_state(self) -> Optional[str]:
        """Get the pending state (if any)."""
        return self._pending_state

    def get_pending_progress(self) -> tuple[int, int]:
        """
        Get pending state confirmation progress.
        
        Returns:
            Tuple of (current_count, required_count)
        """
        return self._pending_count, self._confirmation_frames

    def set_on_state_change(self, callback: callable) -> None:
        """
        Set callback for state changes.
        
        Callback signature: callback(old_state: str, new_state: str)
        """
        self._on_state_change = callback

    def get_state_change_count(self) -> int:
        """Get total number of state transitions."""
        return self._state_change_count

    def reset(self, initial_state: str = "NORMAL") -> None:
        """Reset state machine to initial state."""
        self._current_state = initial_state
        self._pending_state = None
        self._pending_count = 0
        self._history.clear()
        self._state_change_count = 0

    def get_history(self) -> list[str]:
        """Get recent classification history."""
        return list(self._history)
