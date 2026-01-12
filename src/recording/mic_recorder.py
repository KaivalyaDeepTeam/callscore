"""
Microphone recording functionality for live audio capture.
"""
import numpy as np
import sounddevice as sd
import soundfile as sf
from pathlib import Path
from typing import Optional, Callable
from dataclasses import dataclass
from threading import Thread, Event
import queue
import time

from ..utils.logger import get_logger, console
from ..utils.helpers import format_duration


@dataclass
class RecordingConfig:
    """Configuration for audio recording."""
    sample_rate: int = 16000  # Whisper expects 16kHz
    channels: int = 1  # Mono
    dtype: str = "float32"
    device: Optional[int] = None  # None = default device


@dataclass
class RecordingResult:
    """Result of a recording session."""
    audio: np.ndarray  # Recorded audio samples
    sample_rate: int  # Sample rate
    duration: float  # Duration in seconds
    file_path: Optional[str] = None  # Path if saved to file


class MicRecorder:
    """
    Records audio from microphone for transcription.

    Supports:
    - Fixed-duration recording
    - Press-to-stop recording
    - Continuous streaming
    """

    def __init__(self, config: Optional[RecordingConfig] = None):
        """
        Initialize MicRecorder.

        Args:
            config: Recording configuration
        """
        self.config = config or RecordingConfig()
        self.logger = get_logger(self.__class__.__name__)

        self._recording = False
        self._stop_event = Event()
        self._audio_queue: queue.Queue = queue.Queue()

    def list_devices(self) -> list:
        """
        List available audio input devices.

        Returns:
            List of device info dictionaries
        """
        devices = sd.query_devices()
        input_devices = []

        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                input_devices.append({
                    'index': i,
                    'name': device['name'],
                    'channels': device['max_input_channels'],
                    'sample_rate': device['default_samplerate']
                })

        return input_devices

    def print_devices(self):
        """Print available input devices."""
        console.print("\n[bold cyan]Available Audio Input Devices[/bold cyan]")
        console.print("-" * 50)

        devices = self.list_devices()
        if not devices:
            console.print("[red]No input devices found![/red]")
            return

        for device in devices:
            console.print(
                f"  [{device['index']}] {device['name']} "
                f"(channels: {device['channels']}, sr: {device['sample_rate']:.0f})"
            )

        console.print("-" * 50)

    def record_duration(
        self,
        duration: float,
        save_path: Optional[str] = None
    ) -> RecordingResult:
        """
        Record audio for a fixed duration.

        Args:
            duration: Recording duration in seconds
            save_path: Optional path to save recording

        Returns:
            RecordingResult with recorded audio
        """
        self.logger.info(f"Recording for {duration}s...")
        console.print(f"[yellow]Recording for {duration}s...[/yellow]")

        # Calculate samples
        num_samples = int(duration * self.config.sample_rate)

        # Record
        audio = sd.rec(
            num_samples,
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype,
            device=self.config.device
        )

        # Wait for recording to complete
        sd.wait()

        # Flatten if mono
        if self.config.channels == 1:
            audio = audio.flatten()

        console.print("[green]DONE[/green] Recording complete")

        # Save if path provided
        if save_path:
            self._save_audio(audio, save_path)

        return RecordingResult(
            audio=audio,
            sample_rate=self.config.sample_rate,
            duration=len(audio) / self.config.sample_rate,
            file_path=save_path
        )

    def record_until_stop(
        self,
        save_path: Optional[str] = None,
        max_duration: float = 600.0,
        on_stop: Optional[Callable] = None
    ) -> RecordingResult:
        """
        Record until stop() is called or Enter is pressed.

        Args:
            save_path: Optional path to save recording
            max_duration: Maximum recording duration
            on_stop: Callback when recording stops

        Returns:
            RecordingResult with recorded audio
        """
        self.logger.info("Starting recording (press Enter to stop)...")
        console.print("[yellow]Recording... Press Enter to stop[/yellow]")

        self._stop_event.clear()
        self._recording = True
        recorded_chunks = []

        def audio_callback(indata, frames, time_info, status):
            if status:
                self.logger.warning(f"Recording status: {status}")
            if self._recording:
                recorded_chunks.append(indata.copy())

        # Start recording stream
        stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype,
            device=self.config.device,
            callback=audio_callback
        )

        start_time = time.time()

        with stream:
            # Wait for stop signal
            while self._recording and not self._stop_event.is_set():
                # Check max duration
                elapsed = time.time() - start_time
                if elapsed >= max_duration:
                    self.logger.warning(f"Max duration ({max_duration}s) reached")
                    break

                # Update display
                console.print(f"\r[yellow]Recording: {format_duration(elapsed)}[/yellow]", end="")

                # Short sleep to allow keyboard input
                time.sleep(0.1)

                # Check for keyboard input (Enter key)
                try:
                    import select
                    import sys
                    if select.select([sys.stdin], [], [], 0)[0]:
                        sys.stdin.readline()
                        break
                except (ImportError, AttributeError):
                    # Windows doesn't support select on stdin
                    pass

        self._recording = False
        console.print("\n[green]DONE[/green] Recording stopped")

        # Combine chunks
        if not recorded_chunks:
            raise RuntimeError("No audio recorded")

        audio = np.concatenate(recorded_chunks, axis=0)

        # Flatten if mono
        if self.config.channels == 1:
            audio = audio.flatten()

        duration = len(audio) / self.config.sample_rate
        self.logger.info(f"Recorded {format_duration(duration)}")

        # Save if path provided
        if save_path:
            self._save_audio(audio, save_path)

        if on_stop:
            on_stop()

        return RecordingResult(
            audio=audio,
            sample_rate=self.config.sample_rate,
            duration=duration,
            file_path=save_path
        )

    def stop(self):
        """Stop current recording."""
        self._recording = False
        self._stop_event.set()

    def record_stream(
        self,
        chunk_callback: Callable[[np.ndarray], None],
        chunk_duration: float = 0.5
    ):
        """
        Stream audio in chunks to a callback.

        Args:
            chunk_callback: Function called with each audio chunk
            chunk_duration: Duration of each chunk in seconds
        """
        self.logger.info("Starting audio stream...")
        self._stop_event.clear()
        self._recording = True

        chunk_size = int(chunk_duration * self.config.sample_rate)

        def audio_callback(indata, frames, time_info, status):
            if status:
                self.logger.warning(f"Stream status: {status}")
            if self._recording:
                chunk = indata.flatten() if self.config.channels == 1 else indata.copy()
                chunk_callback(chunk)

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype,
            device=self.config.device,
            blocksize=chunk_size,
            callback=audio_callback
        ):
            while self._recording and not self._stop_event.is_set():
                time.sleep(0.1)

        self.logger.info("Audio stream stopped")

    def _save_audio(self, audio: np.ndarray, path: str):
        """Save audio to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        sf.write(
            str(path),
            audio,
            self.config.sample_rate,
            format='WAV',
            subtype='FLOAT'
        )

        self.logger.info(f"Saved recording: {path}")
        console.print(f"[green]DONE[/green] Saved: {path}")

    def test_microphone(self, duration: float = 3.0) -> bool:
        """
        Test microphone by recording briefly.

        Args:
            duration: Test duration in seconds

        Returns:
            True if microphone is working
        """
        console.print(f"[dim]Testing microphone for {duration}s...[/dim]")

        try:
            result = self.record_duration(duration)

            # Check if we got audio
            max_amplitude = np.abs(result.audio).max()
            rms = np.sqrt(np.mean(result.audio ** 2))

            console.print(f"  Peak amplitude: {max_amplitude:.4f}")
            console.print(f"  RMS level: {rms:.4f}")

            if max_amplitude < 0.001:
                console.print("[yellow]WARNING:  Very low audio level - check microphone[/yellow]")
                return False

            console.print("[green]DONE[/green] Microphone test passed")
            return True

        except Exception as e:
            console.print(f"[red]FAILED[/red] Microphone test failed: {e}")
            return False

    def get_input_level(self, duration: float = 0.1) -> float:
        """
        Get current input level.

        Args:
            duration: Sample duration

        Returns:
            RMS level
        """
        audio = sd.rec(
            int(duration * self.config.sample_rate),
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype,
            device=self.config.device
        )
        sd.wait()

        return float(np.sqrt(np.mean(audio ** 2)))
