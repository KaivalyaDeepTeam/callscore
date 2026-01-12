"""
Audio file loading and preprocessing for Whisper models.
"""
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Union
from dataclasses import dataclass
import librosa
import soundfile as sf

from ..utils.logger import get_logger
from ..utils.helpers import validate_audio_file, format_duration


@dataclass
class AudioData:
    """Container for loaded audio data."""
    audio: np.ndarray  # Audio samples
    sample_rate: int  # Sample rate in Hz
    duration: float  # Duration in seconds
    channels: int  # Number of channels (1 for mono)
    source_path: Optional[str] = None


class AudioLoader:
    """
    Loads and preprocesses audio files for Whisper models.

    Whisper expects:
    - Sample rate: 16000 Hz
    - Channels: Mono (1 channel)
    - Format: Float32 numpy array
    """

    WHISPER_SAMPLE_RATE = 16000
    WHISPER_CHANNELS = 1

    def __init__(
        self,
        target_sr: int = 16000,
        mono: bool = True,
        normalize: bool = True
    ):
        """
        Initialize AudioLoader.

        Args:
            target_sr: Target sample rate (16000 for Whisper)
            mono: Convert to mono
            normalize: Normalize audio levels
        """
        self.target_sr = target_sr
        self.mono = mono
        self.normalize = normalize
        self.logger = get_logger(self.__class__.__name__)

    def load(self, audio_path: Union[str, Path]) -> AudioData:
        """
        Load audio file and preprocess for Whisper.

        Args:
            audio_path: Path to audio file

        Returns:
            AudioData with preprocessed audio
        """
        audio_path = str(audio_path)

        # Validate file
        is_valid, error = validate_audio_file(audio_path)
        if not is_valid:
            raise ValueError(error)

        self.logger.info(f"Loading audio: {audio_path}")

        # Load with librosa (handles most formats)
        audio, sr = librosa.load(
            audio_path,
            sr=self.target_sr,
            mono=self.mono
        )

        duration = len(audio) / sr

        self.logger.info(
            f"Loaded: {format_duration(duration)}, "
            f"sr={sr}Hz, shape={audio.shape}"
        )

        # Normalize if requested
        if self.normalize:
            audio = self._normalize_audio(audio)

        return AudioData(
            audio=audio,
            sample_rate=sr,
            duration=duration,
            channels=1 if self.mono else (audio.ndim if audio.ndim > 1 else 1),
            source_path=audio_path
        )

    def load_chunk(
        self,
        audio_path: Union[str, Path],
        start_time: float,
        end_time: float
    ) -> AudioData:
        """
        Load a specific chunk of audio.

        Args:
            audio_path: Path to audio file
            start_time: Start time in seconds
            end_time: End time in seconds

        Returns:
            AudioData for the chunk
        """
        audio_path = str(audio_path)

        # Calculate sample offsets
        offset = start_time
        duration = end_time - start_time

        audio, sr = librosa.load(
            audio_path,
            sr=self.target_sr,
            mono=self.mono,
            offset=offset,
            duration=duration
        )

        if self.normalize:
            audio = self._normalize_audio(audio)

        return AudioData(
            audio=audio,
            sample_rate=sr,
            duration=len(audio) / sr,
            channels=1,
            source_path=audio_path
        )

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to -1.0 to 1.0 range.

        Args:
            audio: Input audio array

        Returns:
            Normalized audio array
        """
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95  # Leave some headroom
        return audio

    def get_duration(self, audio_path: Union[str, Path]) -> float:
        """
        Get duration of audio file without loading it.

        Args:
            audio_path: Path to audio file

        Returns:
            Duration in seconds
        """
        return librosa.get_duration(path=str(audio_path))

    def get_info(self, audio_path: Union[str, Path]) -> dict:
        """
        Get information about an audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with audio info
        """
        audio_path = str(audio_path)

        duration = librosa.get_duration(path=audio_path)

        # Get more info using soundfile
        info = sf.info(audio_path)

        return {
            "path": audio_path,
            "duration": duration,
            "duration_formatted": format_duration(duration),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "format": info.format,
            "subtype": info.subtype,
            "frames": info.frames
        }

    def split_into_chunks(
        self,
        audio_data: AudioData,
        chunk_duration: float = 30.0,
        overlap: float = 0.0
    ) -> list:
        """
        Split audio into chunks for processing.

        Args:
            audio_data: Loaded audio data
            chunk_duration: Duration of each chunk in seconds
            overlap: Overlap between chunks in seconds

        Returns:
            List of AudioData chunks
        """
        audio = audio_data.audio
        sr = audio_data.sample_rate

        chunk_samples = int(chunk_duration * sr)
        overlap_samples = int(overlap * sr)
        step = chunk_samples - overlap_samples

        chunks = []
        start = 0

        while start < len(audio):
            end = min(start + chunk_samples, len(audio))
            chunk_audio = audio[start:end]

            # Pad if necessary
            if len(chunk_audio) < chunk_samples:
                chunk_audio = np.pad(
                    chunk_audio,
                    (0, chunk_samples - len(chunk_audio)),
                    mode='constant'
                )

            chunk_start_time = start / sr
            chunk_end_time = end / sr

            chunks.append(AudioData(
                audio=chunk_audio,
                sample_rate=sr,
                duration=len(chunk_audio) / sr,
                channels=1,
                source_path=audio_data.source_path
            ))

            start += step

        self.logger.info(f"Split audio into {len(chunks)} chunks")
        return chunks

    def resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int = 16000
    ) -> np.ndarray:
        """
        Resample audio to target sample rate.

        Args:
            audio: Input audio array
            orig_sr: Original sample rate
            target_sr: Target sample rate

        Returns:
            Resampled audio array
        """
        if orig_sr == target_sr:
            return audio

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

    def to_mono(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert stereo audio to mono.

        Args:
            audio: Input audio array (may be stereo)

        Returns:
            Mono audio array
        """
        if audio.ndim == 1:
            return audio

        # Average channels
        return np.mean(audio, axis=0)
