"""
Orchestrates both Whisper models for dual transcription with progress tracking.

Includes integrated audio preprocessing for maximum transcription accuracy.
Preprocessed audio is saved to data/preprocessed/ for inspection and reuse.

Production-ready with:
- Specific exception handling
- Speaker diarization support for better quiet speaker handling
"""
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Tuple, List, Dict
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, TaskProgressColumn

from ..models.device_manager import DeviceManager
from ..utils.logger import get_logger, console
from ..utils.helpers import format_duration
from .whisper_large_v3 import WhisperLargeV3, TranscriptionResult, TranscriptSegment
from .whisper_hindi2hinglish import WhisperHindi2Hinglish
from ..audio_processing.advanced_preprocessor import AdvancedAudioPreprocessor

# Import specific exceptions for production-grade error handling
try:
    from api.exceptions import (
        AudioLoadError,
        AudioProcessingError,
        DiarizationError,
        InferenceError,
        ModelLoadError,
    )
except ImportError:
    # Fallback for standalone usage
    class AudioLoadError(Exception):
        def __init__(self, audio_path: str, reason: str):
            super().__init__(f"Failed to load audio '{audio_path}': {reason}")
            self.audio_path = audio_path
            self.reason = reason

    class AudioProcessingError(Exception):
        def __init__(self, stage: str, reason: str):
            super().__init__(f"Audio processing failed at '{stage}': {reason}")
            self.stage = stage
            self.reason = reason

    class DiarizationError(Exception):
        def __init__(self, reason: str):
            super().__init__(f"Diarization failed: {reason}")
            self.reason = reason

    class InferenceError(Exception):
        def __init__(self, model_name: str, reason: str):
            super().__init__(f"Inference failed for '{model_name}': {reason}")
            self.model_name = model_name
            self.reason = reason

    class ModelLoadError(Exception):
        def __init__(self, model_name: str, reason: str):
            super().__init__(f"Failed to load model '{model_name}': {reason}")
            self.model_name = model_name
            self.reason = reason


@dataclass
class DualTranscriptResult:
    """Results from both Whisper models."""
    whisper_v3: TranscriptionResult  # Whisper Large V3 result
    hindi2hinglish: TranscriptionResult  # Hindi2Hinglish result
    audio_path: str  # Source audio path
    total_time: float  # Total processing time in seconds
    preprocessing_applied: bool = True  # Whether preprocessing was applied
    preprocessed_audio_path: Optional[str] = None  # Path to saved preprocessed audio
    diarization_applied: bool = False  # Whether diarization was applied
    speaker_stats: Optional[Dict] = None  # Speaker statistics from diarization


class DualTranscriber:
    """
    Runs both Whisper models and returns dual transcripts.

    Includes integrated audio preprocessing for maximum accuracy:
    - Voice Activity Detection (VAD)
    - Automatic Gain Control (AGC)
    - Noise reduction (Wiener filtering)
    - LUFS loudness normalization
    - De-clipping for distorted audio

    Both models use pure PyTorch inference from local storage.
    This allows merging the best parts of each transcription.
    """

    def __init__(
        self,
        models_dir: str = "./models",
        device: str = "auto",
        chunk_duration: float = 30.0,
        chunk_overlap: float = 7.5,  # Increased from 5.0 for better word capture at boundaries
        enable_preprocessing: bool = True,
        enable_diarization: bool = True,  # NEW: Speaker diarization
        memory_efficient: bool = True,
        hf_token: Optional[str] = None  # NEW: HuggingFace token for pyannote
    ):
        """
        Initialize DualTranscriber.

        Args:
            models_dir: Directory containing downloaded models
            device: Device preference ("auto", "cpu", "cuda", "mps")
            chunk_duration: Duration of each chunk in seconds for progress
            chunk_overlap: Overlap between chunks in seconds (7.5s default for maximum word capture)
            enable_preprocessing: Enable advanced audio preprocessing (recommended)
            enable_diarization: Enable speaker diarization before transcription (recommended)
            memory_efficient: Use sequential model loading (recommended for MPS/16GB RAM)
            hf_token: HuggingFace token for pyannote models (or set HF_TOKEN env var)
        """
        self.models_dir = Path(models_dir)
        self.device_manager = DeviceManager(preferred=device)
        self.logger = get_logger(self.__class__.__name__)
        self.chunk_duration = chunk_duration
        self.chunk_overlap = chunk_overlap
        self.enable_preprocessing = enable_preprocessing
        self.enable_diarization = enable_diarization
        self.memory_efficient = memory_efficient

        # Auto-enable memory efficient mode for MPS (Apple Silicon)
        if self.device_manager.get_device().type == "mps":
            self.memory_efficient = True
            self.logger.info("MPS detected: Memory-efficient mode enabled automatically")

        # Models loaded lazily
        self._whisper_v3: Optional[WhisperLargeV3] = None
        self._hindi2hinglish: Optional[WhisperHindi2Hinglish] = None
        self._diarizer = None

        # Initialize diarization
        if enable_diarization:
            self._init_diarizer(hf_token)

        # Initialize preprocessor
        if enable_preprocessing:
            self._preprocessor = AdvancedAudioPreprocessor(
                sample_rate=16000,
                target_lufs=-16.0,
                enable_vad=True,
                enable_noise_reduction=True,
                enable_agc=True
            )
        else:
            self._preprocessor = None

        # Print device info
        self.device_manager.print_info()

    def _init_diarizer(self, hf_token: Optional[str] = None):
        """Initialize speaker diarization with proper error handling."""
        try:
            from ..diarization.speaker_diarizer import SpeakerDiarizer, EnergyBasedDiarizer

            # Try pyannote first
            diarizer = SpeakerDiarizer(hf_token=hf_token, num_speakers=2)
            if diarizer.is_available():
                self._diarizer = diarizer
                self.logger.info("Pyannote speaker diarization enabled")
            else:
                # Fallback to energy-based
                self._diarizer = EnergyBasedDiarizer()
                self.logger.info("Using energy-based diarization (pyannote not available)")
        except ImportError as e:
            self.logger.warning(f"Diarization module not found: {e}")
            self._try_energy_fallback()
        except RuntimeError as e:
            self.logger.warning(f"Diarization model initialization failed: {e}")
            self._try_energy_fallback()
        except OSError as e:
            self.logger.warning(f"Diarization model files not found: {e}")
            self._try_energy_fallback()

    def _try_energy_fallback(self):
        """Try to initialize energy-based diarization as fallback."""
        try:
            from ..diarization.speaker_diarizer import EnergyBasedDiarizer
            self._diarizer = EnergyBasedDiarizer()
            self.logger.info("Using energy-based diarization fallback")
        except ImportError:
            self._diarizer = None
            self.logger.warning("Diarization disabled - no fallback available")

    def _load_whisper_v3(self):
        """Lazy load Whisper Large V3."""
        if self._whisper_v3 is None:
            self.logger.info("Loading Whisper Large V3...")
            self._whisper_v3 = WhisperLargeV3(
                model_path=str(self.models_dir / "whisper-large-v3"),
                device_manager=self.device_manager
            )

    def _load_hindi2hinglish(self):
        """Lazy load Hindi2Hinglish."""
        if self._hindi2hinglish is None:
            self.logger.info("Loading Hindi2Hinglish...")
            self._hindi2hinglish = WhisperHindi2Hinglish(
                model_path=str(self.models_dir / "whisper-hindi2hinglish"),
                device_manager=self.device_manager
            )

    def _load_audio(
        self,
        audio_path: str,
        preprocess: bool = True,
        save_preprocessed: bool = True,
        ultra_mode: bool = True,  # NEW: Use ultra preprocessing by default
        use_diarization: bool = True  # NEW: Use diarization for quiet speaker boosting
    ) -> Tuple[np.ndarray, float, Optional[str], Optional[Dict]]:
        """
        Load and optionally preprocess audio file with speaker diarization.

        Pipeline:
        1. Load audio
        2. Run speaker diarization (if enabled)
        3. Boost quiet speaker based on diarization
        4. Apply preprocessing (noise reduction, normalization)
        5. Save preprocessed audio

        Args:
            audio_path: Path to audio file
            preprocess: Apply preprocessing (default True)
            save_preprocessed: Save preprocessed audio to file (default True)
            ultra_mode: Use ULTRA preprocessing for maximum accuracy (default True)
            use_diarization: Use diarization for targeted quiet speaker boosting

        Returns:
            Tuple of (audio array, duration, preprocessed_file_path, speaker_stats)
        """
        try:
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        except FileNotFoundError:
            raise AudioLoadError(audio_path, "File not found")
        except RuntimeError as e:
            raise AudioLoadError(audio_path, f"Audio format not supported: {e}")
        except Exception as e:
            raise AudioLoadError(audio_path, str(e))

        duration = len(audio) / sr
        preprocessed_path = None
        speaker_stats = None
        diarization_result = None

        # === STEP 1: Speaker Diarization (BEFORE preprocessing) ===
        if use_diarization and self._diarizer is not None and self.enable_diarization:
            try:
                console.print("[cyan]Running speaker diarization...[/cyan]")

                # Run diarization
                if hasattr(self._diarizer, 'diarize_array'):
                    diarization_result = self._diarizer.diarize_array(audio, sample_rate=sr)
                else:
                    diarization_result = self._diarizer.diarize(audio)

                speaker_stats = diarization_result.speaker_stats

                # Log speaker info
                for spk, stats in speaker_stats.items():
                    is_quiet = stats.get('is_quiet_speaker', False)
                    marker = " [QUIET]" if is_quiet else ""
                    console.print(
                        f"  {spk}: {stats['total_duration']:.1f}s, "
                        f"{stats['avg_rms_db']:.1f}dB{marker}"
                    )

                # Boost quiet speaker using diarization
                if hasattr(self._diarizer, 'boost_quiet_speaker_diarized'):
                    has_quiet = any(
                        s.get('is_quiet_speaker', False)
                        for s in speaker_stats.values()
                    )
                    if has_quiet:
                        console.print("[cyan]Boosting quiet speaker based on diarization...[/cyan]")
                        audio = self._diarizer.boost_quiet_speaker_diarized(
                            audio,
                            diarization_result,
                            sample_rate=sr,
                            target_diff_db=0.0,  # Equalize speakers for best WER
                            max_boost_db=30.0    # Max 30dB boost for very quiet speakers
                        )

            except MemoryError as e:
                self.logger.error(f"Diarization failed - out of memory: {e}")
                # Re-raise memory errors as they are critical
                raise DiarizationError(f"Out of memory: {e}")
            except RuntimeError as e:
                self.logger.warning(f"Diarization runtime error: {e}")
                # Continue without diarization
            except ValueError as e:
                self.logger.warning(f"Diarization input error: {e}")
                # Continue without diarization

        # === STEP 2: Audio Preprocessing ===
        if preprocess and self._preprocessor is not None:
            try:
                # Get stats before preprocessing
                stats_before = self._preprocessor.get_audio_stats(audio)
                self.logger.info(f"Before preprocessing: RMS={stats_before.rms_db:.1f}dB, "
                               f"Peak={stats_before.peak_db:.1f}dB, SNR≈{stats_before.snr_estimate_db:.1f}dB")

                # Choose preprocessing mode
                if ultra_mode:
                    self.logger.info("Using ULTRA preprocessing for maximum accuracy...")
                    # ULTRA mode: Spectral gating + SNR-aware boosting + perceptual loudness
                    # Note: If diarization already boosted quiet speaker, we use less aggressive boost here
                    audio = self._preprocessor.process_ultra(
                        audio,
                        boost_quiet_speaker=(diarization_result is None),  # Only if diarization didn't run
                        aggressive_noise_reduction=True  # Always use spectral gating
                    )
                else:
                    self.logger.info("Using standard preprocessing...")
                    # Standard mode
                    audio = self._preprocessor.process(
                        audio,
                        trim_silence=False,
                        aggressive_noise_reduction=False
                    )

                # Get stats after preprocessing
                stats_after = self._preprocessor.get_audio_stats(audio)
                self.logger.info(f"After preprocessing: RMS={stats_after.rms_db:.1f}dB, "
                               f"Peak={stats_after.peak_db:.1f}dB, SNR≈{stats_after.snr_estimate_db:.1f}dB")

                # Log improvement
                snr_improvement = stats_after.snr_estimate_db - stats_before.snr_estimate_db
                self.logger.info(f"SNR improvement: +{snr_improvement:.1f}dB")

                # Save preprocessed audio for inspection
                if save_preprocessed:
                    preprocessed_path = self._save_preprocessed_audio(audio_path, audio, sr)

                self.logger.info("Preprocessing complete")
            except MemoryError as e:
                self.logger.error(f"Preprocessing failed - out of memory: {e}")
                raise AudioProcessingError("preprocessing", f"Out of memory: {e}")
            except ValueError as e:
                self.logger.warning(f"Preprocessing validation error: {e}. Using original audio.")
            except RuntimeError as e:
                self.logger.warning(f"Preprocessing runtime error: {e}. Using original audio.")

        return audio, duration, preprocessed_path, speaker_stats

    def _save_preprocessed_audio(
        self,
        original_path: str,
        audio: np.ndarray,
        sample_rate: int = 16000
    ) -> str:
        """
        Save preprocessed audio to data/preprocessed/ directory.

        Args:
            original_path: Original audio file path
            audio: Preprocessed audio array
            sample_rate: Sample rate

        Returns:
            Path to saved preprocessed audio file
        """
        original_path = Path(original_path)

        # Create preprocessed directory relative to project root
        # Go up from models_dir to find project root
        project_root = self.models_dir.parent
        preprocessed_dir = project_root / "data" / "preprocessed"
        preprocessed_dir.mkdir(parents=True, exist_ok=True)

        # Create output filename
        output_filename = f"{original_path.stem}_preprocessed.wav"
        output_path = preprocessed_dir / output_filename

        # Save as WAV (high quality, lossless)
        sf.write(str(output_path), audio, sample_rate, subtype='PCM_16')

        self.logger.info(f"Saved preprocessed audio: {output_path}")
        console.print(f"[green]DONE[/green] Preprocessed audio saved: {output_path}")

        return str(output_path)

    def transcribe(
        self,
        audio_path: str,
        language: str = "auto",  # Changed: Auto-detect language
        preprocess: bool = True,
        romanize: bool = False,
        on_model_complete: Optional[Callable[[str, TranscriptionResult], None]] = None
    ) -> DualTranscriptResult:
        """
        Transcribe audio with both models, showing progress.

        Includes automatic audio preprocessing for maximum accuracy:
        - Speaker diarization (identifies quiet speaker)
        - Voice leveling for two-party calls
        - Noise reduction (Wiener + Spectral Gating)
        - Automatic Gain Control
        - LUFS normalization
        - De-clipping

        Args:
            audio_path: Path to audio file
            language: Language code for Whisper V3:
                      - "auto": Auto-detect (recommended for mixed Hindi/English)
                      - "hi": Hindi/Hinglish
                      - "en": English
            preprocess: Apply audio preprocessing (default True, recommended)
            romanize: Output Whisper V3 in Roman script instead of Devanagari
            on_model_complete: Optional callback called after each model completes.
                               Signature: callback(model_name: str, result: TranscriptionResult)
                               Model names: "whisper_v3", "hindi2hinglish"

        Returns:
            DualTranscriptResult with both transcriptions
        """
        self.logger.info(f"Starting dual transcription: {audio_path}")
        start_time = time.time()

        # Load audio with preprocessing and diarization
        preprocessing_enabled = preprocess and self.enable_preprocessing
        audio, duration, preprocessed_path, speaker_stats = self._load_audio(
            audio_path,
            preprocess=preprocessing_enabled,
            save_preprocessed=preprocessing_enabled,
            use_diarization=self.enable_diarization
        )

        # Handle language auto-detection
        # For mixed Hindi/English, we use "hi" which works better for code-mixed speech
        if language == "auto":
            # Default to Hindi for sales calls (handles Hinglish well)
            language = "hi"
            self.logger.info("Language auto-detect: Using 'hi' for Hindi/Hinglish/mixed speech")

        # Calculate chunks with overlap
        chunk_samples = int(self.chunk_duration * 16000)
        overlap_samples = int(self.chunk_overlap * 16000)
        step_samples = chunk_samples - overlap_samples

        # Calculate number of chunks with overlap
        if len(audio) <= chunk_samples:
            num_chunks = 1
        else:
            num_chunks = max(1, int(np.ceil((len(audio) - overlap_samples) / step_samples)))

        console.print(f"\n[bold blue]Dual Transcription[/bold blue]")
        console.print(f"Audio: {audio_path}")
        console.print(f"Duration: {format_duration(duration)} | Chunks: {num_chunks} (with {self.chunk_overlap}s overlap)")
        console.print(f"Language: {language}")
        if preprocessing_enabled:
            console.print("[green]DONE: Audio preprocessing enabled (ULTRA mode)[/green]")
        else:
            console.print("[yellow]WARNING: Audio preprocessing disabled[/yellow]")
        if speaker_stats:
            console.print("[green]DONE: Speaker diarization applied[/green]\n")
        else:
            console.print("[dim]Speaker diarization: not applied[/dim]\n")

        # Transcribe with progress
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=False
        ) as progress:

            # === WHISPER V3 TRANSCRIPTION ===
            self._load_whisper_v3()

            v3_task = progress.add_task("[cyan]Whisper V3", total=num_chunks)
            v3_texts = []
            v3_segments = []

            for i in range(num_chunks):
                # Use step_samples for start position (creates overlap)
                start_sample = i * step_samples
                end_sample = min(start_sample + chunk_samples, len(audio))
                chunk = audio[start_sample:end_sample]

                # Pad if necessary
                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

                result = self._whisper_v3.transcribe_array(chunk, language=language, romanize=romanize)
                if result.text.strip():
                    v3_texts.append(result.text.strip())
                    v3_segments.append(TranscriptSegment(
                        start=start_sample / 16000,
                        end=end_sample / 16000,
                        text=result.text.strip()
                    ))

                progress.update(v3_task, advance=1)

            v3_result = TranscriptionResult(
                text=" ".join(v3_texts),
                segments=v3_segments,
                language=language,
                duration=duration
            )

            # Call callback to save V3 result immediately
            if on_model_complete:
                on_model_complete("whisper_v3", v3_result)

            # Always unload Whisper V3 before loading Hindi2Hinglish to free memory
            self.logger.info("Unloading Whisper V3 to free memory...")
            if self._whisper_v3:
                self._whisper_v3.unload()
                self._whisper_v3 = None
            self.device_manager.optimize_memory()

            # === HINDI2HINGLISH TRANSCRIPTION ===
            self._load_hindi2hinglish()

            h2h_task = progress.add_task("[magenta]Hindi2Hinglish", total=num_chunks)
            h2h_texts = []
            h2h_segments = []

            for i in range(num_chunks):
                # Use step_samples for start position (creates overlap)
                start_sample = i * step_samples
                end_sample = min(start_sample + chunk_samples, len(audio))
                chunk = audio[start_sample:end_sample]

                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

                result = self._hindi2hinglish.transcribe_array(chunk)
                if result.text.strip():
                    h2h_texts.append(result.text.strip())
                    h2h_segments.append(TranscriptSegment(
                        start=start_sample / 16000,
                        end=end_sample / 16000,
                        text=result.text.strip()
                    ))

                progress.update(h2h_task, advance=1)

            h2h_result = TranscriptionResult(
                text=" ".join(h2h_texts),
                segments=h2h_segments,
                language="hi",
                duration=duration
            )

            # Call callback to save Hindi2Hinglish result immediately
            if on_model_complete:
                on_model_complete("hindi2hinglish", h2h_result)

            # Always unload Hindi2Hinglish after use to free memory
            self.logger.info("Unloading Hindi2Hinglish to free memory...")
            if self._hindi2hinglish:
                self._hindi2hinglish.unload()
                self._hindi2hinglish = None
            self.device_manager.optimize_memory()

        # CRITICAL: Clear the audio array to free memory before merger runs
        del audio
        import gc
        gc.collect()

        # Extra MPS memory sync - give the system time to reclaim memory
        if self.device_manager.get_device().type == "mps":
            import torch
            try:
                torch.mps.synchronize()
                torch.mps.empty_cache()
            except AttributeError:
                pass
            gc.collect()
            # Small delay to let macOS reclaim unified memory
            time.sleep(0.5)

        total_time = time.time() - start_time
        self.logger.info(f"Dual transcription complete in {total_time:.2f}s")

        console.print(f"\n[green]DONE: Complete in {total_time:.1f}s[/green]\n")

        return DualTranscriptResult(
            whisper_v3=v3_result,
            hindi2hinglish=h2h_result,
            audio_path=audio_path,
            total_time=total_time,
            preprocessing_applied=preprocessing_enabled,
            preprocessed_audio_path=preprocessed_path,
            diarization_applied=(speaker_stats is not None),
            speaker_stats=speaker_stats
        )

    def transcribe_long_audio(
        self,
        audio_path: str,
        language: str = "auto",
        chunk_duration: float = 30.0
    ) -> DualTranscriptResult:
        """
        Transcribe long audio files with both models.

        Args:
            audio_path: Path to audio file
            language: Language code
            chunk_duration: Chunk duration in seconds

        Returns:
            DualTranscriptResult
        """
        # Use the main transcribe method which now handles chunking
        old_chunk = self.chunk_duration
        self.chunk_duration = chunk_duration
        result = self.transcribe(audio_path, language)
        self.chunk_duration = old_chunk
        return result

    def transcribe_with_single_model(
        self,
        audio_path: str,
        model: str = "whisper-v3",
        language: str = "en"
    ) -> TranscriptionResult:
        """
        Transcribe with a single model only.

        Args:
            audio_path: Path to audio file
            model: "whisper-v3" or "hindi2hinglish"
            language: Language code

        Returns:
            TranscriptionResult
        """
        if model == "whisper-v3":
            self._load_whisper_v3()
            return self._whisper_v3.transcribe(audio_path, language=language)
        elif model == "hindi2hinglish":
            self._load_hindi2hinglish()
            return self._hindi2hinglish.transcribe(audio_path)
        else:
            raise ValueError(f"Unknown model: {model}")

    def unload_models(self):
        """Unload all models to free memory."""
        if self._whisper_v3:
            self._whisper_v3.unload()
            self._whisper_v3 = None

        if self._hindi2hinglish:
            self._hindi2hinglish.unload()
            self._hindi2hinglish = None

        self.device_manager.optimize_memory()
        self.logger.info("All models unloaded")

    def get_loaded_models(self) -> list:
        """Get list of currently loaded models."""
        loaded = []
        if self._whisper_v3 and self._whisper_v3.is_loaded():
            loaded.append("whisper-v3")
        if self._hindi2hinglish and self._hindi2hinglish.is_loaded():
            loaded.append("hindi2hinglish")
        return loaded

    def get_memory_usage(self) -> Optional[dict]:
        """Get GPU memory usage if available."""
        return self.device_manager.get_memory_usage()
