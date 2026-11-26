import logging
import sys

from core.config import get_settings


def setup_logging() -> None:
    """Configure application-wide logging."""

    settings = get_settings()

    logging.basicConfig(
        level=settings.log_level.upper(),
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
