"""Unified logging configuration for medical record tension detector.

Provides centralized logging setup with Rich Handler for colored output
and different log levels (DEBUG, INFO, WARNING, ERROR).
"""

import logging
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# Custom theme for Rich logging with different colors per level
_custom_theme = Theme({
    "trace": "dim cyan",
    "debug": "dim blue",
    "info": "cyan",
    "warning": "yellow",
    "error": "red bold",
    "critical": "red bold reverse",
})

# Global console instance
_console = Console(theme=_custom_theme)

# Log levels mapping
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

# Default log format
DEFAULT_FORMAT = "%(message)s"
DEFAULT_DATE_FORMAT = "[%X]"

# Log file settings
LOG_DIR = Path("logs")
LOG_FILE_NAME = "tension_detector.log"
_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB
_BACKUP_COUNT = 5


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name.

    Args:
        name: Logger name (typically __name__ from the calling module)

    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
    rich_tracebacks: bool = True,
    show_time: bool = True,
) -> None:
    """Setup unified logging configuration.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file for file logging
        rich_tracebacks: Whether to use Rich tracebacks
        show_time: Whether to show timestamps in logs
    """
    numeric_level = LOG_LEVELS.get(level.upper(), logging.INFO)

    # Clear any existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Setup Rich handler for console output
    handlers: list[logging.Handler] = []

    console_handler = RichHandler(
        console=_console,
        rich_tracebacks=rich_tracebacks,
        show_time=show_time,
        show_path=False,
        markup=True,
        log_time_format=DEFAULT_DATE_FORMAT,
    )
    console_handler.setLevel(numeric_level)
    handlers.append(console_handler)

    # Setup file handler if log_file is specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Use standard file handler for file logging
        file_handler = logging.FileHandler(
            log_path,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt=DEFAULT_DATE_FORMAT,
        )
        file_handler.setFormatter(file_formatter)
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        format=DEFAULT_FORMAT,
        datefmt=DEFAULT_DATE_FORMAT,
        handlers=handlers,
        force=True,
    )

    # Set specific logger levels
    # Reduce noise from third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Set our app loggers to the specified level
    logging.getLogger("src").setLevel(numeric_level)


def get_console() -> Console:
    """Get the global Rich console instance.

    Returns:
        Console instance for Rich output
    """
    return _console


def log_exception(logger: logging.Logger, exc: Exception, context: str = "") -> None:
    """Log an exception with context.

    Args:
        logger: Logger instance to use
        exc: Exception to log
        context: Additional context message
    """
    if context:
        logger.error(f"{context}: {exc}")
    else:
        logger.error(str(exc))

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Exception type: {type(exc).__name__}", exc_info=True)


def configure_module_logging(module_name: str, level: str) -> None:
    """Configure logging level for a specific module.

    Args:
        module_name: Name of the module (e.g., "src.extractor")
        level: Log level (DEBUG, INFO, WARNING, ERROR)
    """
    numeric_level = LOG_LEVELS.get(level.upper(), logging.INFO)
    logging.getLogger(module_name).setLevel(numeric_level)
