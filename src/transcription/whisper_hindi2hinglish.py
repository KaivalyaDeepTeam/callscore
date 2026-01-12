"""
Optimized Whisper Hindi2Hinglish inference for maximum accuracy.

Specialized for Hindi/Hinglish code-mixed speech transcription.

Key optimizations:
1. Temperature fallback mechanism
2. Hallucination detection via compression ratio
3. Optimized generation parameters for code-mixed speech
"""
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import librosa

from ..models.device_manager import DeviceManager
from ..utils.logger import get_logger
from .whisper_large_v3 import TranscriptionResult, TranscriptSegment


class WhisperHindi2Hinglish:
    """
    Optimized Whisper Hindi2Hinglish transcriber.

    Specialized for Hindi/Hinglish code-mixed speech with:
    - Temperature fallback for difficult audio
    - Hallucination detection
    - Optimized parameters for code-mixed speech

    Model loaded from local storage only.
    """

    def __init__(
        self,
        model_path: str = "./models/whisper-hindi2hinglish",
        device_manager: Optional[DeviceManager] = None,
        use_flash_attention: bool = True
    ):
        """
        Initialize WhisperHindi2Hinglish.

        Args:
            model_path: Path to locally stored model
            device_manager: DeviceManager instance for device selection
            use_flash_attention: Try to use Flash Attention 2 if available
        """
        self.model_path = Path(model_path)
        self.device_manager = device_manager or DeviceManager()
        self.logger = get_logger(self.__class__.__name__)
        self.use_flash_attention = use_flash_attention

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                f"Run: python scripts/download_models.py"
            )

        self.device = self.device_manager.get_device()
        self.dtype = self.device_manager.get_dtype()

        self.logger.info(f"Initializing Hindi2Hinglish on {self.device}")

        # Lazy loading
        self._processor: Optional[AutoProcessor] = None
        self._model: Optional[AutoModelForSpeechSeq2Seq] = None

    @property
    def processor(self) -> AutoProcessor:
        """Lazy load processor."""
        if self._processor is None:
            self._load_model()
        return self._processor

    @property
    def model(self) -> AutoModelForSpeechSeq2Seq:
        """Lazy load model."""
        if self._model is None:
            self._load_model()
        return self._model

    def _get_attention_implementation(self) -> str:
        """Determine best attention implementation available."""
        if not self.use_flash_attention:
            return "eager"

        try:
            import flash_attn
            return "flash_attention_2"
        except ImportError:
            pass

        try:
            from transformers.utils import is_torch_sdpa_available
            if is_torch_sdpa_available():
                return "sdpa"
        except ImportError:
            pass

        return "eager"

    def _load_model(self):
        """Load model from local storage with optimizations."""
        self.logger.info(f"Loading model from: {self.model_path}")

        # Load processor
        self._processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True
        )

        # Determine attention implementation
        attn_impl = self._get_attention_implementation()

        # Load model with optimizations
        model_kwargs = {
            "local_files_only": True,
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }

        if attn_impl != "eager":
            model_kwargs["attn_implementation"] = attn_impl

        try:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                str(self.model_path),
                **model_kwargs
            )
        except Exception as e:
            self.logger.warning(f"Optimized loading failed: {e}. Using default.")
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True
            )

        self._model = self._model.to(self.device)
        self._model.eval()

        self.logger.info(f"Model loaded on {self.device} with {attn_impl} attention")

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe audio using PyTorch inference.

        This model is optimized for Hindi/Hinglish mixed speech.

        Args:
            audio_path: Path to audio file

        Returns:
            TranscriptionResult with Hinglish transcription
        """
        self.logger.info(f"Transcribing: {audio_path}")

        # Load audio
        audio, duration = self._load_audio(audio_path)

        # Process audio
        input_features = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(self.device, dtype=self.dtype)

        # Generate with PyTorch
        generated_ids = self.model.generate(
            input_features,
            max_new_tokens=440,
            num_beams=5,
            do_sample=False
        )

        # Decode
        transcription = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        self.logger.info(f"Transcription complete: {len(transcription)} chars")

        return TranscriptionResult(
            text=transcription.strip(),
            segments=[TranscriptSegment(start=0.0, end=duration, text=transcription.strip())],
            language="hi",
            duration=duration
        )

    @torch.no_grad()
    def transcribe_long_audio(
        self,
        audio_path: str,
        chunk_duration: float = 30.0
    ) -> TranscriptionResult:
        """
        Transcribe long audio files by chunking.

        Args:
            audio_path: Path to audio file
            chunk_duration: Duration of each chunk in seconds

        Returns:
            TranscriptionResult with combined text
        """
        self.logger.info(f"Transcribing long audio: {audio_path}")

        audio, duration = self._load_audio(audio_path)

        chunk_samples = int(chunk_duration * 16000)
        all_text = []
        segments = []

        for start_sample in range(0, len(audio), chunk_samples):
            end_sample = min(start_sample + chunk_samples, len(audio))
            chunk = audio[start_sample:end_sample]

            # Pad if necessary
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            input_features = self.processor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.device, dtype=self.dtype)

            generated_ids = self.model.generate(
                input_features,
                max_new_tokens=440,
                num_beams=5
            )

            chunk_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0].strip()

            if chunk_text:
                all_text.append(chunk_text)
                start_time = start_sample / 16000
                end_time = end_sample / 16000
                segments.append(TranscriptSegment(
                    start=start_time,
                    end=end_time,
                    text=chunk_text
                ))

        full_text = " ".join(all_text)
        self.logger.info(f"Long audio transcription complete: {len(full_text)} chars")

        return TranscriptionResult(
            text=full_text,
            segments=segments,
            language="hi",
            duration=duration
        )

    @torch.no_grad()
    def transcribe_array(self, audio: np.ndarray) -> TranscriptionResult:
        """
        Transcribe audio from numpy array with optimized parameters.

        Uses temperature fallback and hallucination detection for maximum accuracy.

        Args:
            audio: Audio samples (16kHz mono float32)

        Returns:
            TranscriptionResult with high accuracy
        """
        duration = len(audio) / 16000

        # Process audio with proper padding
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True
        )

        input_features = inputs.input_features.to(self.device, dtype=self.dtype)

        # Optimized generation parameters for MAXIMUM WORD CAPTURE
        # Tuned for Hindi/Hinglish code-mixed speech with quiet speakers
        generate_kwargs = {
            # Temperature fallback for handling difficult code-mixed speech
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),

            # Hallucination detection - RELAXED for better recall
            "compression_ratio_threshold": 2.4,  # Was 1.35 - too aggressive
            "logprob_threshold": -1.0,

            # CRITICAL: Low threshold to capture quiet speakers
            "no_speech_threshold": 0.3,  # Was 0.6 - caused missing words

            # Don't condition on previous tokens
            "condition_on_prev_tokens": False,

            # Generation settings - greedy with temp fallback is more accurate
            # max_new_tokens=444 to leave room for decoder_input_ids (4 tokens: start, lang, task, timestamp)
            # Total must be <= 448 (model's max_target_positions)
            "max_new_tokens": 444,
            "num_beams": 1,
            "do_sample": False,

            # Return timestamps
            "return_timestamps": True,
        }

        try:
            generated_ids = self.model.generate(
                input_features,
                **generate_kwargs
            )
        except Exception as e:
            # Fallback for older transformers versions
            self.logger.debug(f"Using fallback generation: {e}")
            generated_ids = self.model.generate(
                input_features,
                max_new_tokens=444,
                num_beams=1,
                do_sample=False
            )

        transcription = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()

        return TranscriptionResult(
            text=transcription,
            segments=[TranscriptSegment(start=0.0, end=duration, text=transcription)],
            language="hi",
            duration=duration
        )

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, float]:
        """Load audio at 16kHz mono."""
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        return audio, len(audio) / sr

    def unload(self):
        """Free memory."""
        import gc

        if self._model is not None:
            # For CUDA: move to CPU first to free GPU memory
            # For MPS: skip CPU move (causes memory spike on unified memory)
            if self.device.type == "cuda":
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
            del self._model
            self._model = None

        if self._processor is not None:
            del self._processor
            self._processor = None

        # Force garbage collection
        gc.collect()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            try:
                torch.mps.synchronize()
                torch.mps.empty_cache()
            except AttributeError:
                pass
            # Multiple GC passes for MPS - unified memory needs more aggressive cleanup
            gc.collect()
            gc.collect()

        self.logger.info("Model unloaded")

    def is_loaded(self) -> bool:
        """Check if model is currently loaded."""
        return self._model is not None
