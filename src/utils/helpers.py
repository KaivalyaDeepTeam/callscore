"""
Utility helper functions for CallScore.
"""
import os
from pathlib import Path
from typing import Optional, List, Tuple
import hashlib


# Supported audio formats
SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".wma", ".aac"}


def format_timestamp(seconds: float) -> str:
    """
    Format seconds into MM:SS or HH:MM:SS timestamp.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted timestamp string
    """
    seconds = max(0, seconds)

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp(timestamp: str) -> float:
    """
    Parse MM:SS or HH:MM:SS timestamp to seconds.

    Args:
        timestamp: Timestamp string like "01:30" or "01:30:45"

    Returns:
        Time in seconds
    """
    parts = timestamp.strip("[]").split(":")

    if len(parts) == 2:
        minutes, seconds = map(int, parts)
        return minutes * 60 + seconds
    elif len(parts) == 3:
        hours, minutes, seconds = map(int, parts)
        return hours * 3600 + minutes * 60 + seconds
    else:
        raise ValueError(f"Invalid timestamp format: {timestamp}")


def calculate_duration(audio_path: str) -> float:
    """
    Calculate the duration of an audio file.

    Args:
        audio_path: Path to audio file

    Returns:
        Duration in seconds
    """
    import librosa

    duration = librosa.get_duration(path=audio_path)
    return duration


def validate_audio_file(file_path: str) -> Tuple[bool, Optional[str]]:
    """
    Validate that a file is a supported audio file.

    Args:
        file_path: Path to file to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(file_path)

    # Check if file exists
    if not path.exists():
        return False, f"File not found: {file_path}"

    # Check if it's a file (not directory)
    if not path.is_file():
        return False, f"Not a file: {file_path}"

    # Check extension
    if path.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
        return False, f"Unsupported format: {path.suffix}. Supported: {SUPPORTED_AUDIO_FORMATS}"

    # Check file size (not empty)
    if path.stat().st_size == 0:
        return False, f"File is empty: {file_path}"

    return True, None


def get_audio_files(directory: str, recursive: bool = False) -> List[Path]:
    """
    Get all audio files from a directory.

    Args:
        directory: Directory path to search
        recursive: Whether to search subdirectories

    Returns:
        List of audio file paths
    """
    dir_path = Path(directory)

    if not dir_path.exists():
        return []

    audio_files = []

    pattern = "**/*" if recursive else "*"

    for file_path in dir_path.glob(pattern):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_AUDIO_FORMATS:
            audio_files.append(file_path)

    # Sort by name
    audio_files.sort(key=lambda p: p.name.lower())

    return audio_files


def get_file_hash(file_path: str, algorithm: str = "md5") -> str:
    """
    Calculate hash of a file.

    Args:
        file_path: Path to file
        algorithm: Hash algorithm (md5, sha256, etc.)

    Returns:
        Hex digest of file hash
    """
    hash_func = hashlib.new(algorithm)

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)

    return hash_func.hexdigest()


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted size string (e.g., "1.5 GB")
    """
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} PB"


def format_duration(seconds: float) -> str:
    """
    Format duration in human-readable format.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted duration string (e.g., "2m 30s")
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}h {minutes}m {secs}s"


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a string for use as a filename.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename
    """
    # Characters not allowed in filenames
    invalid_chars = '<>:"/\\|?*'

    for char in invalid_chars:
        filename = filename.replace(char, "_")

    # Remove leading/trailing whitespace and dots
    filename = filename.strip(". ")

    # Limit length
    if len(filename) > 200:
        filename = filename[:200]

    return filename or "unnamed"


def ensure_path(path: str) -> Path:
    """
    Ensure a path exists, creating directories if needed.

    Args:
        path: Path to ensure exists

    Returns:
        Path object
    """
    p = Path(path)

    if p.suffix:  # It's a file path
        p.parent.mkdir(parents=True, exist_ok=True)
    else:  # It's a directory
        p.mkdir(parents=True, exist_ok=True)

    return p
