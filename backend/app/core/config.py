"""Application configuration and settings."""

from dataclasses import dataclass


@dataclass
class Settings:
    """Application settings."""
    
    APP_NAME: str = "NeuroPulse"
    VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True


settings = Settings()
