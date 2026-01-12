"""
Audio levelling and normalization utilities.
"""
import numpy as np
from typing import Optional, Tuple
from scipy import signal

from ..utils.logger import get_logger


class AudioLevelling:
    """
    Audio levelling and normalization for consistent audio levels.

    Provides various normalization methods suitable for speech processing.
    """

    def __init__(
        self,
        target_db: float = -20.0,
        sample_rate: int = 16000
    ):
        """
        Initialize AudioLevelling.

        Args:
            target_db: Target loudness in dB
            sample_rate: Sample rate in Hz
        """
        self.target_db = target_db
        self.sample_rate = sample_rate
        self.logger = get_logger(self.__class__.__name__)

    def normalize_peak(
        self,
        audio: np.ndarray,
        target_peak: float = 0.95
    ) -> np.ndarray:
        """
        Normalize audio to a target peak level.

        Args:
            audio: Input audio array
            target_peak: Target peak amplitude (0.0 to 1.0)

        Returns:
            Peak-normalized audio
        """
        max_val = np.abs(audio).max()

        if max_val == 0:
            return audio

        normalized = audio * (target_peak / max_val)

        self.logger.debug(f"Peak normalized: {max_val:.4f} -> {target_peak:.4f}")
        return normalized

    def normalize_rms(
        self,
        audio: np.ndarray,
        target_rms: Optional[float] = None
    ) -> np.ndarray:
        """
        Normalize audio to a target RMS level.

        Args:
            audio: Input audio array
            target_rms: Target RMS level (if None, uses target_db)

        Returns:
            RMS-normalized audio
        """
        if target_rms is None:
            # Convert dB to linear
            target_rms = 10 ** (self.target_db / 20)

        current_rms = np.sqrt(np.mean(audio ** 2))

        if current_rms == 0:
            return audio

        gain = target_rms / current_rms
        normalized = audio * gain

        # Prevent clipping
        max_val = np.abs(normalized).max()
        if max_val > 1.0:
            normalized = normalized / max_val * 0.95

        self.logger.debug(f"RMS normalized: {current_rms:.4f} -> {target_rms:.4f}")
        return normalized

    def apply_compression(
        self,
        audio: np.ndarray,
        threshold_db: float = -20.0,
        ratio: float = 4.0,
        attack_ms: float = 5.0,
        release_ms: float = 50.0
    ) -> np.ndarray:
        """
        Apply dynamic range compression.

        Reduces the dynamic range of audio for more consistent levels.

        Args:
            audio: Input audio array
            threshold_db: Compression threshold in dB
            ratio: Compression ratio (e.g., 4:1)
            attack_ms: Attack time in milliseconds
            release_ms: Release time in milliseconds

        Returns:
            Compressed audio
        """
        self.logger.debug(f"Applying compression: threshold={threshold_db}dB, ratio={ratio}")

        # Convert threshold to linear
        threshold = 10 ** (threshold_db / 20)

        # Time constants
        attack_samples = int(attack_ms * self.sample_rate / 1000)
        release_samples = int(release_ms * self.sample_rate / 1000)

        # Calculate envelope
        envelope = self._calculate_envelope(audio, attack_samples, release_samples)

        # Apply compression
        compressed = audio.copy()

        for i in range(len(audio)):
            level = envelope[i]
            if level > threshold:
                # Calculate gain reduction
                over_threshold_db = 20 * np.log10(level / threshold)
                gain_reduction_db = over_threshold_db * (1 - 1/ratio)
                gain = 10 ** (-gain_reduction_db / 20)
                compressed[i] = audio[i] * gain

        return compressed

    def _calculate_envelope(
        self,
        audio: np.ndarray,
        attack_samples: int,
        release_samples: int
    ) -> np.ndarray:
        """
        Calculate audio envelope using attack/release.

        Args:
            audio: Input audio
            attack_samples: Attack time in samples
            release_samples: Release time in samples

        Returns:
            Envelope array
        """
        abs_audio = np.abs(audio)
        envelope = np.zeros_like(audio)

        attack_coef = np.exp(-1.0 / attack_samples) if attack_samples > 0 else 0
        release_coef = np.exp(-1.0 / release_samples) if release_samples > 0 else 0

        envelope[0] = abs_audio[0]

        for i in range(1, len(audio)):
            if abs_audio[i] > envelope[i-1]:
                envelope[i] = attack_coef * envelope[i-1] + (1 - attack_coef) * abs_audio[i]
            else:
                envelope[i] = release_coef * envelope[i-1] + (1 - release_coef) * abs_audio[i]

        return envelope

    def apply_limiter(
        self,
        audio: np.ndarray,
        ceiling: float = 0.95,
        release_ms: float = 100.0
    ) -> np.ndarray:
        """
        Apply a limiter to prevent clipping.

        Args:
            audio: Input audio array
            ceiling: Maximum output level
            release_ms: Limiter release time in ms

        Returns:
            Limited audio
        """
        release_samples = int(release_ms * self.sample_rate / 1000)

        abs_audio = np.abs(audio)
        gain = np.ones_like(audio)

        # Calculate gain reduction needed
        for i in range(len(audio)):
            if abs_audio[i] > ceiling:
                gain[i] = ceiling / abs_audio[i]

        # Smooth gain changes
        smoothed_gain = self._smooth_gain(gain, release_samples)

        return audio * smoothed_gain

    def _smooth_gain(self, gain: np.ndarray, release_samples: int) -> np.ndarray:
        """Smooth gain changes to avoid artifacts."""
        smoothed = gain.copy()
        coef = np.exp(-1.0 / release_samples) if release_samples > 0 else 0

        for i in range(1, len(gain)):
            if gain[i] < smoothed[i-1]:
                smoothed[i] = gain[i]  # Fast attack
            else:
                smoothed[i] = coef * smoothed[i-1] + (1 - coef) * gain[i]

        return smoothed

    def remove_dc_offset(self, audio: np.ndarray) -> np.ndarray:
        """
        Remove DC offset from audio.

        Args:
            audio: Input audio array

        Returns:
            Audio with DC offset removed
        """
        dc_offset = np.mean(audio)
        corrected = audio - dc_offset

        self.logger.debug(f"Removed DC offset: {dc_offset:.6f}")
        return corrected

    def apply_high_pass_filter(
        self,
        audio: np.ndarray,
        cutoff_hz: float = 80.0,
        order: int = 4
    ) -> np.ndarray:
        """
        Apply high-pass filter to remove low-frequency noise.

        Args:
            audio: Input audio array
            cutoff_hz: Cutoff frequency in Hz
            order: Filter order

        Returns:
            Filtered audio
        """
        nyquist = self.sample_rate / 2
        normalized_cutoff = cutoff_hz / nyquist

        b, a = signal.butter(order, normalized_cutoff, btype='high')
        filtered = signal.filtfilt(b, a, audio)

        return filtered.astype(np.float32)

    def process(
        self,
        audio: np.ndarray,
        remove_dc: bool = True,
        high_pass: bool = True,
        normalize: bool = True,
        compress: bool = False,
        limit: bool = True
    ) -> np.ndarray:
        """
        Apply full audio processing chain.

        Args:
            audio: Input audio array
            remove_dc: Remove DC offset
            high_pass: Apply high-pass filter
            normalize: Apply RMS normalization
            compress: Apply compression
            limit: Apply limiter

        Returns:
            Processed audio
        """
        self.logger.info("Applying audio levelling chain")

        processed = audio.astype(np.float32)

        if remove_dc:
            processed = self.remove_dc_offset(processed)

        if high_pass:
            processed = self.apply_high_pass_filter(processed)

        if compress:
            processed = self.apply_compression(processed)

        if normalize:
            processed = self.normalize_rms(processed)

        if limit:
            processed = self.apply_limiter(processed)

        return processed

    def get_audio_stats(self, audio: np.ndarray) -> dict:
        """
        Get audio statistics.

        Args:
            audio: Input audio array

        Returns:
            Dictionary with audio stats
        """
        return {
            "peak": float(np.abs(audio).max()),
            "peak_db": float(20 * np.log10(np.abs(audio).max() + 1e-10)),
            "rms": float(np.sqrt(np.mean(audio ** 2))),
            "rms_db": float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-10)),
            "dc_offset": float(np.mean(audio)),
            "dynamic_range_db": float(20 * np.log10(np.abs(audio).max() / (np.sqrt(np.mean(audio ** 2)) + 1e-10)))
        }
