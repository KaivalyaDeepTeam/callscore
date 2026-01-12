"""
Optimized Whisper Large V3 inference for maximum transcription accuracy.

Multilingual support for: Russian, Hindi, English, Arabic, Italian, Spanish

Key optimizations for accuracy:
1. Temperature fallback mechanism (0.0 -> 0.2 -> 0.4 -> 0.6 -> 0.8 -> 1.0)
2. Compression ratio threshold to detect hallucinations
3. Log probability threshold for confidence
4. No-speech threshold for silence detection
5. condition_on_prev_tokens=False for better accuracy
6. Flash Attention 2 / SDPA for efficiency
7. Proper attention mask handling
8. Language-specific romanization prompts
"""
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass
from transformers import WhisperProcessor, WhisperForConditionalGeneration, AutoProcessor
import librosa
import warnings

from ..models.device_manager import DeviceManager
from ..utils.logger import get_logger


@dataclass
class TranscriptSegment:
    """A single transcription segment with timestamps."""
    start: float  # Start time in seconds
    end: float  # End time in seconds
    text: str  # Transcribed text


@dataclass
class TranscriptionResult:
    """Complete transcription result."""
    text: str  # Full transcription text
    segments: List[TranscriptSegment]  # Segments with timestamps
    language: str  # Detected or specified language
    duration: float  # Audio duration in seconds


# Optimal generation parameters for MAXIMUM WORD CAPTURE
# Tuned for phone calls with quiet speakers - prioritizes recall over precision
# Based on OpenAI Whisper source code defaults
OPTIMAL_GENERATE_KWARGS = {
    # Use greedy decoding with temperature fallback for best accuracy
    "num_beams": 1,  # Greedy decoding (faster and often more accurate with temp fallback)
    "do_sample": False,

    # Temperature fallback mechanism - key for accuracy
    # Starts with greedy (0.0), falls back to higher temps if compression ratio is bad
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),

    # Hallucination detection thresholds - RELAXED for better word capture
    "compression_ratio_threshold": 2.4,  # OpenAI default is 2.4, was 1.35 (too aggressive)
    "logprob_threshold": -1.0,  # Keep at -1.0 (OpenAI default)

    # Silence detection - CRITICAL: Lower threshold to capture quiet speech
    # OpenAI default is 0.6, but for quiet speakers we need lower
    "no_speech_threshold": 0.3,  # Was 0.6 - too high, missing quiet speech

    # CRITICAL: Don't condition on previous tokens for better accuracy
    # This prevents error propagation across chunks
    "condition_on_prev_tokens": False,

    # Token limits (444 to leave room for 4 decoder_input_ids tokens)
    "max_new_tokens": 444,  # Maximum generation length

    # Return timestamps for segmentation
    "return_timestamps": True,
}

# Language-specific romanization prompts for "Prompt + language=en" methodology
# When combined with language="en", this forces Whisper to output phonetic text in Roman script
# IMPORTANT: Keep prompts SHORT (~30 tokens max) to stay within Whisper's 448 token limit
# The prompts provide style hints for romanization without exceeding limits

ROMANIZATION_PROMPTS = {
    # Russian - Cyrillic to Latin transliteration
    "ru": """Zdravstvuyte, kak dela? Kompaniya, produkt, skidka, Premium Plan. Da, khorosho, spasibo.""",

    # Hindi - Devanagari to Latin (Hinglish style)
    "hi": """Namaste, kaise ho? Company name, product, EMI, Pro Plan. Theek hai, haan ji.""",

    # Arabic - Arabic script to Latin transliteration
    "ar": """Marhaba, kaif halak? Sharikat, muntaj, taqseet, Premium Plan. Naam, shukran, tamam.""",

    # English - No romanization needed, but included for completeness
    "en": """Hello, how are you? Company name, product, pricing, Premium Plan. Yes, thank you.""",

    # Italian - Latin script, no romanization needed
    "it": """Buongiorno, come sta? Azienda, prodotto, sconto, Piano Premium. Sì, grazie, perfetto.""",

    # Spanish - Latin script, no romanization needed
    "es": """Hola, cómo está? Empresa, producto, descuento, Plan Premium. Sí, gracias, perfecto.""",
}

# Supported languages configuration
SUPPORTED_LANGUAGES = {
    "ru": {"name": "Russian", "script": "cyrillic", "romanizable": True},
    "hi": {"name": "Hindi", "script": "devanagari", "romanizable": True},
    "en": {"name": "English", "script": "latin", "romanizable": False},
    "ar": {"name": "Arabic", "script": "arabic", "romanizable": True},
    "it": {"name": "Italian", "script": "latin", "romanizable": False},
    "es": {"name": "Spanish", "script": "latin", "romanizable": False},
}

# Default prompt for backwards compatibility
ROMANIZED_PROMPT = ROMANIZATION_PROMPTS["hi"]


class WhisperLargeV3:
    """
    Optimized Whisper Large V3 transcriber for maximum accuracy.

    Multilingual support for: Russian (ru), Hindi (hi), English (en), Arabic (ar), Italian (it), Spanish (es)

    Key features:
    - Temperature fallback mechanism for handling difficult audio
    - Hallucination detection via compression ratio
    - Flash Attention 2 / SDPA for efficiency
    - Proper attention mask handling
    - Language-specific romanization (Cyrillic, Devanagari, Arabic to Latin)
    - Automatic language detection support

    Model is loaded from local storage (./models/whisper-large-v3/).
    No internet connection required after initial download.
    """

    def __init__(
        self,
        model_path: str = "./models/whisper-large-v3",
        device_manager: Optional[DeviceManager] = None,
        use_flash_attention: bool = True
    ):
        """
        Initialize WhisperLargeV3.

        Args:
            model_path: Path to locally stored model
            device_manager: DeviceManager instance for device selection
            use_flash_attention: Try to use Flash Attention 2 if available
        """
        self.model_path = Path(model_path)
        self.device_manager = device_manager or DeviceManager()
        self.logger = get_logger(self.__class__.__name__)
        self.use_flash_attention = use_flash_attention

        # Validate model exists locally
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                f"Run: python scripts/download_models.py"
            )

        self.device = self.device_manager.get_device()
        self.dtype = self.device_manager.get_dtype()

        self.logger.info(f"Initializing Whisper Large V3 on {self.device}")

        # Lazy loading - model loaded on first use
        self._processor: Optional[WhisperProcessor] = None
        self._model: Optional[WhisperForConditionalGeneration] = None

    @property
    def processor(self) -> WhisperProcessor:
        """Lazy load processor."""
        if self._processor is None:
            self._load_model()
        return self._processor

    @property
    def model(self) -> WhisperForConditionalGeneration:
        """Lazy load model."""
        if self._model is None:
            self._load_model()
        return self._model

    def _get_attention_implementation(self) -> str:
        """Determine best attention implementation available."""
        if not self.use_flash_attention:
            return "eager"

        # Check for Flash Attention 2
        try:
            import flash_attn
            self.logger.info("Flash Attention 2 available")
            return "flash_attention_2"
        except ImportError:
            pass

        # Check for SDPA (PyTorch 2.0+)
        try:
            from transformers.utils import is_torch_sdpa_available
            if is_torch_sdpa_available():
                self.logger.info("Using PyTorch SDPA attention")
                return "sdpa"
        except ImportError:
            pass

        self.logger.info("Using default attention implementation")
        return "eager"

    def _load_model(self):
        """Load model from local storage with optimizations."""
        self.logger.info(f"Loading model from: {self.model_path}")

        # Load processor (tokenizer + feature extractor)
        self._processor = WhisperProcessor.from_pretrained(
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
            "use_safetensors": True,  # Use safetensors for faster loading
        }

        # Add attention implementation if supported
        if attn_impl != "eager":
            model_kwargs["attn_implementation"] = attn_impl

        try:
            self._model = WhisperForConditionalGeneration.from_pretrained(
                str(self.model_path),
                **model_kwargs
            )
        except Exception as e:
            self.logger.warning(f"Failed to load with optimizations: {e}. Falling back to default.")
            self._model = WhisperForConditionalGeneration.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True
            )

        # Move to device
        self._model = self._model.to(self.device)
        self._model.eval()

        # Log model info
        self.logger.info(f"Model loaded successfully on {self.device}")
        self.logger.info(f"Attention implementation: {attn_impl}")
        self.logger.info(f"Dtype: {self.dtype}")

    @torch.no_grad()
    def transcribe(
        self,
        audio_path: str,
        language: str = "hi",
        task: str = "transcribe",
        romanize: bool = False
    ) -> TranscriptionResult:
        """
        Transcribe audio file using optimized inference.

        Uses temperature fallback and hallucination detection for maximum accuracy.

        Args:
            audio_path: Path to audio file
            language: Language code ("hi" for Hindi, "en" for English)
            task: "transcribe" or "translate" (translate to English)
            romanize: If True, output in Roman script instead of Devanagari

        Returns:
            TranscriptionResult with text and segments
        """
        self.logger.info(f"Transcribing: {audio_path}")

        # Load and preprocess audio
        audio, duration = self._load_audio(audio_path)

        return self.transcribe_array(audio, language=language, task=task, romanize=romanize)

    @torch.no_grad()
    def transcribe_optimized(
        self,
        audio: np.ndarray,
        language: str = "hi",
        task: str = "transcribe"
    ) -> TranscriptionResult:
        """
        Transcribe with all optimizations enabled.

        This method uses:
        - Temperature fallback for difficult audio
        - Compression ratio threshold for hallucination detection
        - Proper attention masking
        - Sequential decoding for long audio

        Args:
            audio: Audio samples (16kHz mono float32)
            language: Language code
            task: "transcribe" or "translate"

        Returns:
            TranscriptionResult with high accuracy
        """
        duration = len(audio) / 16000

        # Process audio with attention mask
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            truncation=False,
            padding="longest",
            return_attention_mask=True
        )

        input_features = inputs.input_features.to(self.device, dtype=self.dtype)

        # Get attention mask if available
        attention_mask = None
        if hasattr(inputs, 'attention_mask') and inputs.attention_mask is not None:
            attention_mask = inputs.attention_mask.to(self.device)

        # Build generation kwargs
        generate_kwargs = OPTIMAL_GENERATE_KWARGS.copy()
        generate_kwargs["language"] = language
        generate_kwargs["task"] = task

        # Generate with optimized parameters
        try:
            outputs = self.model.generate(
                input_features,
                attention_mask=attention_mask,
                **generate_kwargs
            )
        except Exception as e:
            # Fallback to simpler generation if advanced features fail
            self.logger.warning(f"Optimized generation failed: {e}. Using fallback.")
            outputs = self.model.generate(
                input_features,
                max_new_tokens=444,
                language=language,
                task=task
            )

        # Decode
        transcription = self.processor.batch_decode(
            outputs,
            skip_special_tokens=True
        )[0]

        self.logger.info(f"Transcription complete: {len(transcription)} chars")

        return TranscriptionResult(
            text=transcription.strip(),
            segments=[TranscriptSegment(start=0.0, end=duration, text=transcription.strip())],
            language=language,
            duration=duration
        )

    @torch.no_grad()
    def transcribe_with_timestamps(
        self,
        audio_path: str,
        language: str = "hi"
    ) -> TranscriptionResult:
        """
        Transcribe with word-level timestamps.

        Args:
            audio_path: Path to audio file
            language: Language code

        Returns:
            TranscriptionResult with timestamp segments
        """
        self.logger.info(f"Transcribing with timestamps: {audio_path}")

        audio, duration = self._load_audio(audio_path)

        input_features = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(self.device, dtype=self.dtype)

        forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=language,
            task="transcribe"
        )

        # Generate with timestamps
        generated_ids = self.model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=440,
            return_timestamps=True
        )

        # Decode
        output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            output_offsets=True
        )

        transcription = output[0] if isinstance(output, list) else output

        return TranscriptionResult(
            text=transcription.strip() if isinstance(transcription, str) else transcription.get("text", "").strip(),
            segments=[],
            language=language,
            duration=duration
        )

    @torch.no_grad()
    def transcribe_long_audio(
        self,
        audio_path: str,
        language: str = "hi",
        chunk_duration: float = 30.0
    ) -> TranscriptionResult:
        """
        Transcribe long audio files by chunking.

        Args:
            audio_path: Path to audio file
            language: Language code
            chunk_duration: Duration of each chunk in seconds

        Returns:
            TranscriptionResult with combined text
        """
        self.logger.info(f"Transcribing long audio: {audio_path}")

        audio, duration = self._load_audio(audio_path)

        # Calculate chunk samples
        chunk_samples = int(chunk_duration * 16000)
        all_text = []
        segments = []

        # Process chunks
        for start_sample in range(0, len(audio), chunk_samples):
            end_sample = min(start_sample + chunk_samples, len(audio))
            chunk = audio[start_sample:end_sample]

            # Pad if necessary (Whisper expects 30s chunks)
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))

            # Process chunk
            input_features = self.processor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.device, dtype=self.dtype)

            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=language,
                task="transcribe"
            )

            generated_ids = self.model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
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

            self.logger.debug(f"Chunk {start_sample//chunk_samples + 1}: {chunk_text[:50]}...")

        full_text = " ".join(all_text)
        self.logger.info(f"Long audio transcription complete: {len(full_text)} chars")

        return TranscriptionResult(
            text=full_text,
            segments=segments,
            language=language,
            duration=duration
        )

    @torch.no_grad()
    def transcribe_array(
        self,
        audio: np.ndarray,
        language: str = "hi",
        task: str = "transcribe",
        romanize: bool = False
    ) -> TranscriptionResult:
        """
        Transcribe audio from numpy array with optimized parameters.

        Uses temperature fallback and hallucination detection for maximum accuracy.

        Args:
            audio: Audio samples (16kHz mono float32)
            language: Language code
            task: "transcribe" or "translate"
            romanize: If True, output in Roman script instead of Devanagari

        Returns:
            TranscriptionResult with high accuracy
        """
        duration = len(audio) / 16000

        # Process audio with proper padding and attention mask
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True
        )

        input_features = inputs.input_features.to(self.device, dtype=self.dtype)

        # Build optimized generation kwargs - TUNED FOR MAXIMUM WORD CAPTURE
        generate_kwargs = {
            # Temperature fallback for handling difficult audio
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),

            # Hallucination detection - RELAXED for better recall
            "compression_ratio_threshold": 2.4,  # OpenAI default, captures more speech
            "logprob_threshold": -1.0,

            # CRITICAL: Low threshold to capture quiet speakers
            "no_speech_threshold": 0.3,  # Was 0.6 - caused missing words

            # Don't condition on previous tokens (prevents error propagation)
            "condition_on_prev_tokens": False,

            # Generation settings
            # max_new_tokens=444 to leave room for decoder_input_ids (4 tokens: start, lang, task, timestamp)
            # Total must be <= 448 (model's max_target_positions)
            "max_new_tokens": 444,
            "num_beams": 1,  # Greedy with temp fallback is more accurate than beam search
            "do_sample": False,

            # Language settings
            "language": language,
            "task": task,

            # Return timestamps for better segmentation
            "return_timestamps": True,
        }

        # Romanization: Use "Prompt + language=en" methodology for Whisper Large V3
        # This forces Whisper to output phonetic text in Roman/Latin script
        # 1. Set language="en" to force Latin character output
        # 2. Use language-specific romanization prompt to guide transcription style
        # 3. Reduce max_new_tokens to leave room for prompt within 448 token limit
        if romanize and language in SUPPORTED_LANGUAGES and SUPPORTED_LANGUAGES[language]["romanizable"]:
            # Get language-specific romanization prompt
            romanization_prompt = ROMANIZATION_PROMPTS.get(language, ROMANIZED_PROMPT)

            generate_kwargs["language"] = "en"  # Force Latin script output
            generate_kwargs["max_new_tokens"] = 400  # Reduced to leave room for prompt tokens
            generate_kwargs["prompt_ids"] = self.processor.get_prompt_ids(
                romanization_prompt,
                return_tensors="pt"
            ).to(self.device)
            self.logger.info(f"Romanization: Using language=en + {SUPPORTED_LANGUAGES[language]['name']} prompt for phonetic Roman script output")

        try:
            generated_ids = self.model.generate(
                input_features,
                **generate_kwargs
            )
        except Exception as e:
            # Fallback for older transformers versions
            self.logger.warning(f"Primary generation failed: {e}. Using fallback.")

            # CRITICAL: Respect romanization in fallback path too
            fallback_language = "en" if romanize else language

            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=fallback_language,
                task=task
            )

            fallback_kwargs = {
                "forced_decoder_ids": forced_decoder_ids,
                "max_new_tokens": 400 if romanize else 444,  # Reduced for romanize to fit prompt
                "num_beams": 1,
                "do_sample": False
            }

            # Add prompt for romanization even in fallback
            if romanize and language in SUPPORTED_LANGUAGES and SUPPORTED_LANGUAGES[language]["romanizable"]:
                romanization_prompt = ROMANIZATION_PROMPTS.get(language, ROMANIZED_PROMPT)
                fallback_kwargs["prompt_ids"] = self.processor.get_prompt_ids(
                    romanization_prompt,
                    return_tensors="pt"
                ).to(self.device)
                self.logger.info(f"Fallback: Using romanization with language=en for {SUPPORTED_LANGUAGES[language]['name']}")

            generated_ids = self.model.generate(
                input_features,
                **fallback_kwargs
            )

        transcription = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()

        return TranscriptionResult(
            text=transcription,
            segments=[TranscriptSegment(start=0.0, end=duration, text=transcription)],
            language=language,
            duration=duration
        )

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, float]:
        """
        Load and preprocess audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (audio array, duration in seconds)
        """
        # Load audio at 16kHz mono (Whisper's expected format)
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        duration = len(audio) / sr

        return audio, duration

    def unload(self):
        """Unload model to free memory."""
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

        # Clear GPU memory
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
