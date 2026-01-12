"""
Logging setup for CallScore.
"""
import logging
import sys
from pathlib import Path
from typing import Optional
from rich.logging import RichHandler
from rich.console import Console

# Global console for rich output
console = Console()

# Cache for loggers
_loggers: dict = {}


def setup_logger(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None
) -> logging.Logger:
    """
    Setup the root logger with rich formatting.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to log file
        log_format: Optional custom format string

    Returns:
        Configured root logger
    """
    # Get root logger
    root_logger = logging.getLogger("callscore")

    # Clear existing handlers
    root_logger.handlers.clear()

    # Set level
    log_level = getattr(logging, level.upper(), logging.INFO)
    root_logger.setLevel(log_level)

    # Rich console handler
    rich_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=True,
        markup=True
    )
    rich_handler.setLevel(log_level)
    root_logger.addHandler(rich_handler)

    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_format = log_format or "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(file_format))
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a specific module.

    Args:
        name: Logger name (usually __name__ or class name)

    Returns:
        Logger instance
    """
    if name in _loggers:
        return _loggers[name]

    # Create child logger under callscore namespace
    logger = logging.getLogger(f"callscore.{name}")
    _loggers[name] = logger

    return logger


class LoggerMixin:
    """Mixin class to add logging capability to any class."""

    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger


def log_section(title: str, char: str = "=", width: int = 60):
    """Print a section header to the console."""
    console.print(f"\n{char * width}")
    console.print(f"[bold blue]{title}[/bold blue]")
    console.print(f"{char * width}\n")


def log_success(message: str):
    """Print a success message."""
    console.print(f"[green]SUCCESS: {message}[/green]")


def log_error(message: str):
    """Print an error message."""
    console.print(f"[red]ERROR: {message}[/red]")


def log_warning(message: str):
    """Print a warning message."""
    console.print(f"[yellow]WARNING: {message}[/yellow]")


def log_info(message: str):
    """Print an info message."""
    console.print(f"[blue]INFO: {message}[/blue]")
