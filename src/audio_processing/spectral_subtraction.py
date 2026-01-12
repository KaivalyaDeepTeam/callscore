"""
Spectral subtraction for noise reduction in audio.
"""
import numpy as np
from typing import Optional, Tuple
from scipy import signal
from scipy.fft import fft, ifft

from ..utils.logger import get_logger


class SpectralSubtraction:
    """
    Noise reduction using spectral subtraction.

    This technique estimates noise from the signal and subtracts
    it in the frequency domain to reduce background noise.
    """

    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 512,
        noise_estimate_frames: int = 10,
        alpha: float = 2.0,
        beta: float = 0.01
    ):
        """
        Initialize SpectralSubtraction.

        Args:
            n_fft: FFT window size
            hop_length: Hop length between frames
            noise_estimate_frames: Number of initial frames for noise estimation
            alpha: Over-subtraction factor (higher = more aggressive)
            beta: Spectral floor (prevents musical noise)
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.noise_estimate_frames = noise_estimate_frames
        self.alpha = alpha
        self.beta = beta
        self.logger = get_logger(self.__class__.__name__)

    def reduce_noise(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        noise_sample: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply noise reduction to audio.

        Args:
            audio: Input audio array
            sample_rate: Sample rate in Hz
            noise_sample: Optional noise-only sample for estimation

        Returns:
            Noise-reduced audio array
        """
        self.logger.info("Applying spectral subtraction noise reduction")

        # Ensure float32
        audio = audio.astype(np.float32)

        # Estimate noise spectrum
        if noise_sample is not None:
            noise_spectrum = self._estimate_noise_spectrum(noise_sample)
        else:
            # Use first few frames as noise estimate
            noise_frames = int(self.noise_estimate_frames * self.hop_length)
            noise_sample = audio[:min(noise_frames, len(audio))]
            noise_spectrum = self._estimate_noise_spectrum(noise_sample)

        # Apply spectral subtraction
        enhanced = self._apply_spectral_subtraction(audio, noise_spectrum)

        self.logger.info("Noise reduction complete")
        return enhanced

    def _estimate_noise_spectrum(self, noise_sample: np.ndarray) -> np.ndarray:
        """
        Estimate noise power spectrum from sample.

        Args:
            noise_sample: Audio sample containing noise

        Returns:
            Estimated noise power spectrum
        """
        # Compute STFT
        f, t, stft_result = signal.stft(
            noise_sample,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length
        )

        # Average power spectrum across frames
        noise_power = np.mean(np.abs(stft_result) ** 2, axis=1)

        return noise_power

    def _apply_spectral_subtraction(
        self,
        audio: np.ndarray,
        noise_spectrum: np.ndarray
    ) -> np.ndarray:
        """
        Apply spectral subtraction to audio.

        Args:
            audio: Input audio
            noise_spectrum: Estimated noise power spectrum

        Returns:
            Enhanced audio
        """
        # Compute STFT
        f, t, stft_result = signal.stft(
            audio,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length
        )

        # Get magnitude and phase
        magnitude = np.abs(stft_result)
        phase = np.angle(stft_result)

        # Power spectrum
        power = magnitude ** 2

        # Subtract noise (with over-subtraction factor)
        noise_spectrum = noise_spectrum.reshape(-1, 1)
        enhanced_power = power - self.alpha * noise_spectrum

        # Apply spectral floor
        floor = self.beta * noise_spectrum
        enhanced_power = np.maximum(enhanced_power, floor)

        # Convert back to magnitude
        enhanced_magnitude = np.sqrt(enhanced_power)

        # Reconstruct complex STFT
        enhanced_stft = enhanced_magnitude * np.exp(1j * phase)

        # Inverse STFT
        _, enhanced = signal.istft(
            enhanced_stft,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length
        )

        # Match original length
        if len(enhanced) > len(audio):
            enhanced = enhanced[:len(audio)]
        elif len(enhanced) < len(audio):
            enhanced = np.pad(enhanced, (0, len(audio) - len(enhanced)))

        return enhanced.astype(np.float32)

    def estimate_snr(self, audio: np.ndarray, noise_sample: np.ndarray) -> float:
        """
        Estimate Signal-to-Noise Ratio.

        Args:
            audio: Full audio signal
            noise_sample: Noise-only sample

        Returns:
            Estimated SNR in dB
        """
        signal_power = np.mean(audio ** 2)
        noise_power = np.mean(noise_sample ** 2)

        if noise_power == 0:
            return float('inf')

        snr = 10 * np.log10(signal_power / noise_power)
        return snr

    def adaptive_reduce_noise(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        frame_duration: float = 0.02,
        smoothing: float = 0.9
    ) -> np.ndarray:
        """
        Apply adaptive noise reduction.

        Updates noise estimate over time for non-stationary noise.

        Args:
            audio: Input audio array
            sample_rate: Sample rate in Hz
            frame_duration: Frame duration in seconds
            smoothing: Smoothing factor for noise estimate update

        Returns:
            Noise-reduced audio
        """
        self.logger.info("Applying adaptive noise reduction")

        frame_size = int(frame_duration * sample_rate)
        hop = frame_size // 2

        # Initialize with first frame
        noise_spectrum = self._estimate_noise_spectrum(audio[:frame_size])

        enhanced_frames = []

        for start in range(0, len(audio) - frame_size, hop):
            frame = audio[start:start + frame_size]

            # Check if frame is likely noise (low energy)
            frame_energy = np.mean(frame ** 2)
            if frame_energy < np.mean(audio ** 2) * 0.1:
                # Update noise estimate
                current_noise = self._estimate_noise_spectrum(frame)
                noise_spectrum = smoothing * noise_spectrum + (1 - smoothing) * current_noise

            # Apply subtraction to frame
            enhanced = self._apply_spectral_subtraction(frame, noise_spectrum)
            enhanced_frames.append(enhanced)

        # Overlap-add reconstruction
        output_length = len(audio)
        output = np.zeros(output_length, dtype=np.float32)
        window = signal.windows.hann(frame_size)

        for i, frame in enumerate(enhanced_frames):
            start = i * hop
            end = min(start + frame_size, output_length)
            actual_len = end - start
            output[start:end] += frame[:actual_len] * window[:actual_len]

        # Normalize
        max_val = np.abs(output).max()
        if max_val > 0:
            output = output / max_val * 0.95

        return output
