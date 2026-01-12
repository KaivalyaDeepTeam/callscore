"""Transcription modules."""
from .whisper_large_v3 import WhisperLargeV3, TranscriptionResult, TranscriptSegment
from .whisper_hindi2hinglish import WhisperHindi2Hinglish
from .dual_transcriber import DualTranscriber, DualTranscriptResult

__all__ = [
    "WhisperLargeV3",
    "WhisperHindi2Hinglish",
    "DualTranscriber",
    "TranscriptionResult",
    "TranscriptSegment",
    "DualTranscriptResult",
]
