"""NeuroPulse Backend Entry Point."""

from app.core.config import settings


def main() -> None:
    """Initialize and run the NeuroPulse backend."""
    print(f"NeuroPulse backend initialized")
    print(f"Environment: {settings.ENVIRONMENT}")
    print(f"Debug mode: {settings.DEBUG}")


if __name__ == "__main__":
    main()
