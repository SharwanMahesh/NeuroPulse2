"""
NeuroPulse Baseline Calibrator - Phase 3
Per-user baseline calibration and feature normalization.

Features normalized:
- ear_avg
- blink_rate
- gaze_stability
- motion_energy

Usage:
    calibrator = BaselineCalibrator()
    calibrator.start_calibration()
    
    # During calibration period
    calibrator.update(features)
    
    # After calibration
    if calibrator.is_calibrated():
        normalized = calibrator.normalize(features)
"""

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# =============================================================================
# Configuration
# =============================================================================

# Default calibration duration in seconds
DEFAULT_CALIBRATION_DURATION = 60.0

# Minimum samples required for valid calibration
MIN_CALIBRATION_SAMPLES = 30

# Features to calibrate
CALIBRATED_FEATURES = ["ear_avg", "blink_rate", "gaze_stability", "motion_energy"]

# Features that need warm-up period (rolling window features like blink_rate)
# These features only use samples from the second half of calibration
WARMUP_FEATURES = ["blink_rate"]

# Epsilon for safe division (avoid division by zero)
STD_EPSILON = 1e-6

# Minimum standard deviation floors per feature
# Prevents tiny std from causing z-score explosions
# These represent reasonable minimum variability for each metric
MIN_STD_FLOORS = {
    "ear_avg": 0.02,          # EAR typically varies by at least 0.02
    "blink_rate": 3.0,        # Blink rate varies by at least 3 blinks/min
    "gaze_stability": 0.02,   # Gaze stability has natural jitter (was 0.001)
    "motion_energy": 0.003,   # Motion needs higher floor to prevent z-score explosions (was 0.0005)
}

# Default baseline file path
DEFAULT_BASELINE_PATH = Path(__file__).parent / "baseline_data.json"

# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class FeatureStats:
    """Statistics for a single feature."""
    mean: float = 0.0
    std: float = 0.0
    sample_count: int = 0
    
    # Running statistics (for online calculation)
    _sum: float = field(default=0.0, repr=False)
    _sum_sq: float = field(default=0.0, repr=False)


@dataclass
class BaselineData:
    """Complete baseline data for all features."""
    ear_avg: FeatureStats = field(default_factory=FeatureStats)
    blink_rate: FeatureStats = field(default_factory=FeatureStats)
    gaze_stability: FeatureStats = field(default_factory=FeatureStats)
    motion_energy: FeatureStats = field(default_factory=FeatureStats)
    
    calibration_duration: float = 0.0
    calibration_timestamp: float = 0.0
    total_samples: int = 0


# =============================================================================
# Helper Functions
# =============================================================================

def safe_float(value: float) -> float:
    """Ensure value is a valid float (not NaN or Inf)."""
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return value


def compute_std(sum_val: float, sum_sq: float, count: int) -> float:
    """
    Compute standard deviation from running sums.
    
    Uses the formula: std = sqrt(E[X^2] - E[X]^2)
    """
    if count < 2:
        return 0.0
    
    mean = sum_val / count
    variance = (sum_sq / count) - (mean * mean)
    
    # Handle numerical errors that might make variance slightly negative
    if variance < 0:
        variance = 0.0
    
    return math.sqrt(variance)


# =============================================================================
# Baseline Calibrator Class
# =============================================================================

class BaselineCalibrator:
    """
    Per-user baseline calibration and feature normalization.
    
    Collects feature values during a calibration period, computes
    mean and standard deviation for each feature, and provides
    z-score normalization for real-time use.
    """

    def __init__(
        self,
        calibration_duration: float = DEFAULT_CALIBRATION_DURATION,
        baseline_path: Optional[Path] = None,
        auto_load: bool = True,
    ):
        """
        Initialize the calibrator.
        
        Args:
            calibration_duration: Duration of calibration period in seconds
            baseline_path: Path to save/load baseline data
            auto_load: Whether to automatically load existing baseline
        """
        self._calibration_duration = calibration_duration
        self._baseline_path = baseline_path or DEFAULT_BASELINE_PATH
        
        # State
        self._is_calibrating = False
        self._is_calibrated = False
        self._calibration_start_time: float = 0.0
        
        # Baseline data
        self._baseline = BaselineData()
        
        # Running statistics during calibration
        self._feature_stats: dict[str, FeatureStats] = {
            name: FeatureStats() for name in CALIBRATED_FEATURES
        }
        
        # Separate stats for warm-up features (only use second half of calibration)
        self._warmup_feature_stats: dict[str, FeatureStats] = {
            name: FeatureStats() for name in WARMUP_FEATURES
        }
        
        # Progress tracking
        self._last_progress_print_time: float = 0.0
        self._last_normalized_print_time: float = 0.0
        
        # Auto-load existing baseline
        if auto_load:
            self._load_baseline()

    def start_calibration(self) -> None:
        """Start the calibration period."""
        print(f"Starting calibration ({self._calibration_duration:.0f} seconds)...")
        print("Please maintain a normal, alert state during calibration.")
        print("-" * 50)
        
        self._is_calibrating = True
        self._is_calibrated = False
        self._calibration_start_time = time.time()
        
        # Reset statistics
        self._feature_stats = {
            name: FeatureStats() for name in CALIBRATED_FEATURES
        }
        self._warmup_feature_stats = {
            name: FeatureStats() for name in WARMUP_FEATURES
        }

    def update(self, features: dict) -> None:
        """
        Update calibration with new feature values.
        
        Args:
            features: Dictionary of feature values from FeatureExtractor
        """
        if not self._is_calibrating:
            return
        
        current_time = time.time()
        elapsed = current_time - self._calibration_start_time
        
        # Check if calibration period is complete
        if elapsed >= self._calibration_duration:
            self.finish_calibration()
            return
        
        # Determine if we're past the warm-up period (second half of calibration)
        # This allows rolling-window features like blink_rate to stabilize
        past_warmup = elapsed >= (self._calibration_duration / 2)
        
        # Update running statistics for each feature
        for feature_name in CALIBRATED_FEATURES:
            value = features.get(feature_name, 0.0)
            
            # Skip invalid values
            if math.isnan(value) or math.isinf(value):
                continue
            
            stats = self._feature_stats[feature_name]
            stats._sum += value
            stats._sum_sq += value * value
            stats.sample_count += 1
            
            # For warm-up features, also collect stats in second half only
            if past_warmup and feature_name in WARMUP_FEATURES:
                warmup_stats = self._warmup_feature_stats[feature_name]
                warmup_stats._sum += value
                warmup_stats._sum_sq += value * value
                warmup_stats.sample_count += 1
        
        # Print progress every 5 seconds
        if current_time - self._last_progress_print_time >= 5.0:
            self._print_calibration_progress(elapsed)
            self._last_progress_print_time = current_time

    def finish_calibration(self) -> None:
        """Complete calibration and compute baseline statistics."""
        if not self._is_calibrating:
            return
        
        self._is_calibrating = False
        
        # Check if we have enough samples
        min_samples = min(
            stats.sample_count for stats in self._feature_stats.values()
        )
        
        if min_samples < MIN_CALIBRATION_SAMPLES:
            print(f"ERROR: Calibration failed - insufficient samples ({min_samples})")
            print(f"Required: {MIN_CALIBRATION_SAMPLES}")
            return
        
        # Compute final statistics for each feature
        total_samples = 0
        for feature_name in CALIBRATED_FEATURES:
            # For warm-up features, use stats from second half of calibration
            # This allows rolling-window features to stabilize first
            if feature_name in WARMUP_FEATURES:
                stats = self._warmup_feature_stats[feature_name]
                # Fall back to full stats if warm-up stats are insufficient
                if stats.sample_count < MIN_CALIBRATION_SAMPLES:
                    stats = self._feature_stats[feature_name]
            else:
                stats = self._feature_stats[feature_name]
            
            # Compute mean and std
            mean = stats._sum / stats.sample_count
            std = compute_std(stats._sum, stats._sum_sq, stats.sample_count)
            
            # Store in baseline
            setattr(self._baseline, feature_name, FeatureStats(
                mean=mean,
                std=std,
                sample_count=stats.sample_count,
            ))
            
            total_samples += stats.sample_count
        
        # Store metadata
        self._baseline.calibration_duration = time.time() - self._calibration_start_time
        self._baseline.calibration_timestamp = time.time()
        self._baseline.total_samples = total_samples // len(CALIBRATED_FEATURES)
        
        self._is_calibrated = True
        
        # Save to file
        self._save_baseline()
        
        # Print summary
        self._print_calibration_summary()

    def normalize(self, features: dict) -> dict:
        """
        Normalize features using z-score normalization.
        
        Args:
            features: Dictionary of raw feature values
        
        Returns:
            Dictionary of normalized feature values (z-scores)
        """
        normalized = {}
        
        for feature_name in CALIBRATED_FEATURES:
            raw_value = features.get(feature_name, 0.0)
            
            # Handle invalid input
            if math.isnan(raw_value) or math.isinf(raw_value):
                normalized[feature_name] = 0.0
                continue
            
            # Get baseline statistics
            stats: FeatureStats = getattr(self._baseline, feature_name, None)
            
            if stats is None:
                # No valid baseline - return 0
                normalized[feature_name] = 0.0
            else:
                # Use the larger of actual std or the minimum floor
                # This prevents tiny std from causing z-score explosions
                min_std = MIN_STD_FLOORS.get(feature_name, STD_EPSILON)
                effective_std = max(stats.std, min_std)
                
                # Z-score normalization: z = (x - mean) / std
                z_score = (raw_value - stats.mean) / effective_std
                normalized[feature_name] = safe_float(z_score)
        
        # Debug printing disabled for performance
        # Uncomment below for debugging:
        # current_time = time.time()
        # if self._is_calibrated and current_time - self._last_normalized_print_time >= 1.0:
        #     self._print_normalized_features(features, normalized)
        #     self._last_normalized_print_time = current_time
        
        return normalized

    def is_calibrated(self) -> bool:
        """Check if calibration is complete and valid."""
        return self._is_calibrated

    def is_calibrating(self) -> bool:
        """Check if calibration is in progress."""
        return self._is_calibrating

    def get_baseline(self) -> BaselineData:
        """Get the current baseline data."""
        return self._baseline

    def reset(self) -> None:
        """Reset calibration state (does not delete saved baseline)."""
        self._is_calibrating = False
        self._is_calibrated = False
        self._calibration_start_time = 0.0
        self._baseline = BaselineData()
        self._feature_stats = {
            name: FeatureStats() for name in CALIBRATED_FEATURES
        }

    # =========================================================================
    # Persistence
    # =========================================================================

    def _save_baseline(self) -> None:
        """Save baseline data to JSON file."""
        try:
            self._baseline_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Convert to serializable format
            data = {
                "calibration_duration": self._baseline.calibration_duration,
                "calibration_timestamp": self._baseline.calibration_timestamp,
                "total_samples": self._baseline.total_samples,
                "features": {}
            }
            
            for feature_name in CALIBRATED_FEATURES:
                stats: FeatureStats = getattr(self._baseline, feature_name)
                data["features"][feature_name] = {
                    "mean": stats.mean,
                    "std": stats.std,
                    "sample_count": stats.sample_count,
                }
            
            with open(self._baseline_path, "w") as f:
                json.dump(data, f, indent=2)
            
            print(f"Baseline saved to: {self._baseline_path}")
            
        except Exception as e:
            print(f"ERROR: Failed to save baseline: {e}")

    def _load_baseline(self) -> bool:
        """Load baseline data from JSON file."""
        if not self._baseline_path.exists():
            return False
        
        try:
            with open(self._baseline_path, "r") as f:
                data = json.load(f)
            
            # Restore baseline data
            self._baseline.calibration_duration = data.get("calibration_duration", 0.0)
            self._baseline.calibration_timestamp = data.get("calibration_timestamp", 0.0)
            self._baseline.total_samples = data.get("total_samples", 0)
            
            features_data = data.get("features", {})
            
            for feature_name in CALIBRATED_FEATURES:
                if feature_name in features_data:
                    stats_data = features_data[feature_name]
                    setattr(self._baseline, feature_name, FeatureStats(
                        mean=stats_data.get("mean", 0.0),
                        std=stats_data.get("std", 0.0),
                        sample_count=stats_data.get("sample_count", 0),
                    ))
            
            # Check if baseline is valid
            min_samples = min(
                getattr(self._baseline, name).sample_count
                for name in CALIBRATED_FEATURES
            )
            
            if min_samples >= MIN_CALIBRATION_SAMPLES:
                self._is_calibrated = True
                print(f"Loaded existing baseline from: {self._baseline_path}")
                print(f"  Samples: {self._baseline.total_samples}")
                print(f"  Duration: {self._baseline.calibration_duration:.1f}s")
                return True
            
            return False
            
        except Exception as e:
            print(f"WARNING: Failed to load baseline: {e}")
            return False

    # =========================================================================
    # Output Helpers
    # =========================================================================

    def _print_calibration_progress(self, elapsed: float) -> None:
        """Print calibration progress."""
        remaining = self._calibration_duration - elapsed
        percent = (elapsed / self._calibration_duration) * 100
        
        sample_count = min(
            stats.sample_count for stats in self._feature_stats.values()
        )
        
        print(
            f"Calibrating: {percent:5.1f}% | "
            f"Elapsed: {elapsed:5.1f}s | "
            f"Remaining: {remaining:5.1f}s | "
            f"Samples: {sample_count}"
        )

    def _print_calibration_summary(self) -> None:
        """Print calibration summary."""
        print("=" * 50)
        print("CALIBRATION COMPLETE")
        print("=" * 50)
        print(f"Duration: {self._baseline.calibration_duration:.1f} seconds")
        print(f"Samples:  {self._baseline.total_samples}")
        print()
        print("Baseline Statistics:")
        print("-" * 50)
        print(f"{'Feature':<20} {'Mean':>12} {'Std':>12}")
        print("-" * 50)
        
        for feature_name in CALIBRATED_FEATURES:
            stats: FeatureStats = getattr(self._baseline, feature_name)
            print(f"{feature_name:<20} {stats.mean:>12.5f} {stats.std:>12.5f}")
        
        print("=" * 50)

    def _print_normalized_features(self, raw: dict, normalized: dict) -> None:
        """Print normalized feature values."""
        parts = []
        for feature_name in CALIBRATED_FEATURES:
            raw_val = raw.get(feature_name, 0.0)
            norm_val = normalized.get(feature_name, 0.0)
            
            # Short name for display
            short_name = {
                "ear_avg": "EAR",
                "blink_rate": "Blink",
                "gaze_stability": "Gaze",
                "motion_energy": "Motion",
            }.get(feature_name, feature_name)
            
            parts.append(f"{short_name}: {raw_val:.3f} → z={norm_val:+.2f}")
        
        print("NORMALIZED | " + " | ".join(parts))
