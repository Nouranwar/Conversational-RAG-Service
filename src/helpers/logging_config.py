
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler

APP_LOGGERS = (
    "main",
    "controllers",
    "routes",
    "stores",
    "models",
    "helpers",
)


def setup_logging(level: str = "INFO") -> None:

    numeric = getattr(logging, level.upper(), logging.INFO)

    if not isinstance(numeric, int):
        numeric = logging.INFO

    # Create logs directory
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    # Log format
    log_format = (
        "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    )

    formatter = logging.Formatter(
        log_format,
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Terminal handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File handler with rotation
    file_handler = RotatingFileHandler(
        logs_dir / "app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    # Configure root logger
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Configure application loggers
    for name in APP_LOGGERS:
        logging.getLogger(name).setLevel(numeric)
