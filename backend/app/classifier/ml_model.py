"""
NeuroPulse ML Classifier - Phase 4B
Lightweight machine learning classifier for cognitive state prediction.

Uses synthetic data generated from rule-based classifier for training.
"""

import random
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from app.classifier.rules import RuleBasedClassifier, CognitiveState


# =============================================================================
# Configuration
# =============================================================================

# Number of synthetic samples to generate per class
SAMPLES_PER_CLASS = 500

# Random seed for reproducibility
RANDOM_SEED = 42

# Feature names in order
FEATURE_NAMES = ["ear_avg", "blink_rate", "gaze_stability", "motion_energy"]

# All possible states
STATES = [s.value for s in CognitiveState]


# =============================================================================
# Synthetic Data Generator
# =============================================================================

class SyntheticDataGenerator:
    """
    Generates synthetic normalized feature vectors and labels them
    using the rule-based classifier for training data.
    """

    def __init__(self, rule_classifier: Optional[RuleBasedClassifier] = None):
        self._rule_classifier = rule_classifier or RuleBasedClassifier()
        self._rng = random.Random(RANDOM_SEED)

    def _generate_feature_vector(self, target_state: str) -> dict:
        """
        Generate a feature vector likely to be classified as target_state.
        
        Uses knowledge of rule thresholds to generate realistic z-scores.
        """
        # Base random values (z-scores typically in range -3 to +3)
        features = {
            "ear_avg": self._rng.gauss(0, 1),
            "blink_rate": self._rng.gauss(0, 1),
            "gaze_stability": self._rng.gauss(0, 1),
            "motion_energy": self._rng.gauss(0, 1),
        }
        
        if target_state == "FATIGUED":
            # Low EAR (droopy eyes)
            features["ear_avg"] = self._rng.uniform(-3.0, -1.2)
            # Low to normal blink rate
            features["blink_rate"] = self._rng.uniform(-2.0, 0.5)
            # Variable gaze and motion
            features["gaze_stability"] = self._rng.uniform(-1.0, 1.5)
            features["motion_energy"] = self._rng.uniform(-1.5, 1.0)
            
        elif target_state == "OVERLOADED":
            # Normal to slightly low EAR
            features["ear_avg"] = self._rng.uniform(-1.0, 0.5)
            # High blink rate OR high gaze instability
            # Aligned with rule thresholds: blink >= 2.0, gaze >= 2.0
            if self._rng.random() > 0.5:
                features["blink_rate"] = self._rng.uniform(2.0, 3.5)  # Match rule threshold
                features["gaze_stability"] = self._rng.uniform(-0.5, 1.8)
            else:
                features["blink_rate"] = self._rng.uniform(-0.5, 1.8)
                features["gaze_stability"] = self._rng.uniform(2.0, 3.5)  # Match rule threshold
            # Elevated motion
            features["motion_energy"] = self._rng.uniform(1.0, 3.0)
            
        elif target_state == "FOCUSED":
            # Alert EAR (above threshold)
            features["ear_avg"] = self._rng.uniform(-0.3, 1.5)
            # Normal blink rate
            features["blink_rate"] = self._rng.uniform(-0.8, 0.8)
            # Very stable gaze (low variance)
            features["gaze_stability"] = self._rng.uniform(-2.0, -0.5)
            # Low motion
            features["motion_energy"] = self._rng.uniform(-2.0, -0.3)
            
        else:  # NORMAL
            # All features near baseline, with wider range to cover gray areas
            # This helps prevent false OVERLOADED predictions for mild elevations
            features["ear_avg"] = self._rng.uniform(-0.8, 1.0)
            features["blink_rate"] = self._rng.uniform(-1.0, 1.8)  # Wider range below OVERLOADED threshold
            features["gaze_stability"] = self._rng.uniform(-1.0, 1.8)  # Wider range below threshold
            features["motion_energy"] = self._rng.uniform(-1.0, 1.0)
        
        return features

    def generate_dataset(self, samples_per_class: int = SAMPLES_PER_CLASS) -> tuple:
        """
        Generate synthetic dataset with balanced classes.
        
        Returns:
            Tuple of (X: np.ndarray, y: list[str])
        """
        X_list = []
        y_list = []
        
        for state in STATES:
            generated = 0
            attempts = 0
            max_attempts = samples_per_class * 10
            
            while generated < samples_per_class and attempts < max_attempts:
                attempts += 1
                
                # Generate features targeting this state
                features = self._generate_feature_vector(state)
                
                # Verify using rule classifier
                actual_state, _ = self._rule_classifier.classify(features)
                
                if actual_state == state:
                    # Convert to feature vector
                    x = [features[name] for name in FEATURE_NAMES]
                    X_list.append(x)
                    y_list.append(state)
                    generated += 1
            
            # Fill remaining with any samples if needed
            while generated < samples_per_class:
                features = self._generate_feature_vector(state)
                x = [features[name] for name in FEATURE_NAMES]
                X_list.append(x)
                # Use actual classification
                actual_state, _ = self._rule_classifier.classify(features)
                y_list.append(actual_state)
                generated += 1
        
        return np.array(X_list), y_list


# =============================================================================
# ML Classifier
# =============================================================================

class MLClassifier:
    """
    Lightweight ML classifier for cognitive state prediction.
    
    Uses RandomForest for:
    - Fast inference
    - Probability estimates
    - No need for feature scaling
    - Handles non-linear boundaries
    """

    def __init__(self):
        self._model: Optional[RandomForestClassifier] = None
        self._label_encoder = LabelEncoder()
        self._is_trained = False
        self._feature_names = FEATURE_NAMES

    def train(self, samples_per_class: int = SAMPLES_PER_CLASS) -> dict:
        """
        Train the classifier on synthetic data.
        
        Returns:
            Training statistics dictionary
        """
        print("Generating synthetic training data...")
        generator = SyntheticDataGenerator()
        X, y = generator.generate_dataset(samples_per_class)
        
        print(f"Training ML classifier on {len(X)} samples...")
        
        # Encode labels
        self._label_encoder.fit(STATES)
        y_encoded = self._label_encoder.transform(y)
        
        # Train RandomForest
        self._model = RandomForestClassifier(
            n_estimators=20,          # Reduced for faster inference
            max_depth=6,              # Shallower trees for speed
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=1,                 # Single thread for inference predictability
        )
        
        self._model.fit(X, y_encoded)
        self._is_trained = True
        
        # Compute class distribution
        class_counts = {}
        for state in STATES:
            class_counts[state] = sum(1 for label in y if label == state)
        
        # Training accuracy (sanity check)
        train_accuracy = self._model.score(X, y_encoded)
        
        stats = {
            "samples": len(X),
            "class_distribution": class_counts,
            "train_accuracy": train_accuracy,
            "n_estimators": 50,
            "max_depth": 8,
        }
        
        print(f"Training complete. Accuracy: {train_accuracy:.2%}")
        print(f"Class distribution: {class_counts}")
        
        return stats

    def predict(self, features: dict) -> tuple[str, float]:
        """
        Predict cognitive state with confidence.
        
        Args:
            features: Dictionary of normalized feature z-scores
        
        Returns:
            Tuple of (predicted_state, confidence)
        """
        if not self._is_trained or self._model is None:
            return "NORMAL", 0.0
        
        # Convert to feature vector
        try:
            x = np.array([[features.get(name, 0.0) for name in FEATURE_NAMES]])
        except (TypeError, ValueError):
            return "NORMAL", 0.0
        
        # Get probabilities directly (more efficient than predict + predict_proba)
        probabilities = self._model.predict_proba(x)[0]
        
        # Find best class
        best_idx = int(np.argmax(probabilities))
        state = self._label_encoder.inverse_transform([best_idx])[0]
        confidence = float(probabilities[best_idx])
        
        return state, confidence

    def predict_with_proba(self, features: dict) -> tuple[str, float, dict]:
        """
        Predict cognitive state with confidence AND full probability distribution.
        
        This is more efficient than calling predict() and predict_proba() separately.
        
        Args:
            features: Dictionary of normalized feature z-scores
        
        Returns:
            Tuple of (predicted_state, confidence, probabilities_dict)
        """
        if not self._is_trained or self._model is None:
            default_proba = {state: 0.25 for state in STATES}
            return "NORMAL", 0.0, default_proba
        
        try:
            x = np.array([[features.get(name, 0.0) for name in FEATURE_NAMES]])
            probabilities = self._model.predict_proba(x)[0]
            
            # Build probability dict
            proba_dict = {
                self._label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            
            # Find best class
            best_idx = int(np.argmax(probabilities))
            state = self._label_encoder.inverse_transform([best_idx])[0]
            confidence = float(probabilities[best_idx])
            
            return state, confidence, proba_dict
        except Exception:
            default_proba = {state: 0.25 for state in STATES}
            return "NORMAL", 0.0, default_proba

    def predict_proba(self, features: dict) -> dict[str, float]:
        """
        Get probabilities for all states.
        
        Args:
            features: Dictionary of normalized feature z-scores
        
        Returns:
            Dictionary mapping state names to probabilities
        """
        if not self._is_trained or self._model is None:
            return {state: 0.25 for state in STATES}
        
        try:
            x = np.array([[features.get(name, 0.0) for name in FEATURE_NAMES]])
            probabilities = self._model.predict_proba(x)[0]
            
            return {
                self._label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
        except Exception:
            return {state: 0.25 for state in STATES}

    def is_trained(self) -> bool:
        """Check if model is trained."""
        return self._is_trained

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        if not self._is_trained or self._model is None:
            return {name: 0.0 for name in FEATURE_NAMES}
        
        importances = self._model.feature_importances_
        return {
            name: float(imp)
            for name, imp in zip(FEATURE_NAMES, importances)
        }
