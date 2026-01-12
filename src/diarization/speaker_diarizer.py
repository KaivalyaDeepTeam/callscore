"""
Speaker Diarization for Two-Party Sales Calls.

Uses pyannote-audio for speaker identification BEFORE transcription.
This improves transcription accuracy by:
1. Identifying speaker boundaries
2. Applying per-speaker audio enhancement (boost quiet speaker)
3. Providing cleaner single-speaker segments to Whisper

For installation:
    pip install pyannote-audio

Requires HuggingFace token with access to pyannote models:
    https://huggingface.co/pyannote/speaker-diarization-3.1
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from pathlib import Path
import warnings

from ..utils.logger import get_logger


@dataclass
class SpeakerSegment:
    """A segment belonging to a specific speaker."""
    speaker: str  # Speaker label (e.g., "SPEAKER_00", "SPEAKER_01")
    start: float  # Start time in seconds
    end: float    # End time in seconds

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class DiarizationResult:
    """Result of speaker diarization."""
    segments: List[SpeakerSegment]
    num_speakers: int
    speaker_stats: Dict[str, dict]  # Per-speaker statistics
    audio_duration: float


class SpeakerDiarizer:
    """
    Speaker diarization using pyannote-audio.

    Optimized for two-party phone calls (sales calls).
    Identifies which speaker is quieter for targeted boosting.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        num_speakers: int = 2,
        min_segment_duration: float = 0.5
    ):
        """
        Initialize SpeakerDiarizer.

        Args:
            hf_token: HuggingFace token for pyannote models
            num_speakers: Expected number of speakers (2 for sales calls)
            min_segment_duration: Minimum segment duration in seconds
        """
        self.hf_token = hf_token
        self.num_speakers = num_speakers
        self.min_segment_duration = min_segment_duration
        self.logger = get_logger(self.__class__.__name__)

        self._pipeline = None
        self._is_available = None

    def is_available(self) -> bool:
        """Check if pyannote-audio is available."""
        if self._is_available is not None:
            return self._is_available

        try:
            from pyannote.audio import Pipeline
            self._is_available = True
            self.logger.info("pyannote-audio is available")
        except ImportError:
            self._is_available = False
            self.logger.warning(
                "pyannote-audio not installed. Install with: pip install pyannote-audio"
            )

        return self._is_available

    def _load_pipeline(self):
        """Lazy load pyannote pipeline."""
        if self._pipeline is not None:
            return

        if not self.is_available():
            raise ImportError("pyannote-audio is not installed")

        from pyannote.audio import Pipeline
        import torch
        import os

        self.logger.info("Loading pyannote speaker diarization pipeline...")

        # Get token from environment if not provided
        if self.hf_token is None:
            self.hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
            if self.hf_token:
                self.logger.info(f"Using HF token from environment (length: {len(self.hf_token)})")

        if self.hf_token is None:
            raise ValueError(
                "HuggingFace token required for pyannote models. "
                "Set HF_TOKEN environment variable or pass hf_token parameter. "
                "Get token at: https://huggingface.co/settings/tokens"
            )

        # Models to try in order of preference
        models_to_try = [
            "pyannote/speaker-diarization-3.1",
            "pyannote/speaker-diarization-3.0",
            "pyannote/speaker-diarization@2.1",
        ]

        device = torch.device("mps" if torch.backends.mps.is_available()
                             else "cuda" if torch.cuda.is_available()
                             else "cpu")

        last_error = None
        for model_name in models_to_try:
            try:
                self.logger.info(f"Trying to load: {model_name}")
                self._pipeline = Pipeline.from_pretrained(
                    model_name,
                    token=self.hf_token
                )
                self._pipeline = self._pipeline.to(device)
                self.logger.info(f"Pyannote pipeline loaded: {model_name} on {device}")
                return  # Success!

            except Exception as e:
                last_error = e
                error_msg = str(e)
                if "401" in error_msg or "gated" in error_msg.lower():
                    self.logger.warning(
                        f"Access denied for {model_name}. "
                        f"Please visit https://huggingface.co/{model_name} and accept the terms."
                    )
                else:
                    self.logger.warning(f"Failed to load {model_name}: {e}")
                continue

        # All models failed
        self.logger.error(
            f"Failed to load any pyannote model. Last error: {last_error}\n"
            f"Please ensure you have:\n"
            f"1. A valid HF token in .env (HF_TOKEN=hf_...)\n"
            f"2. Accepted model terms at https://huggingface.co/pyannote/speaker-diarization-3.1\n"
            f"3. Accepted segmentation terms at https://huggingface.co/pyannote/segmentation-3.0"
        )
        raise last_error

    def diarize(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None
    ) -> DiarizationResult:
        """
        Perform speaker diarization on audio file.

        Args:
            audio_path: Path to audio file
            num_speakers: Override default number of speakers

        Returns:
            DiarizationResult with speaker segments
        """
        self._load_pipeline()

        n_speakers = num_speakers or self.num_speakers

        self.logger.info(f"Diarizing audio: {audio_path}")

        # Run diarization
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diarization = self._pipeline(
                audio_path,
                num_speakers=n_speakers
            )

        # Convert to segments
        # Handle pyannote-audio 4.x DiarizeOutput vs 3.x Annotation
        annotation = getattr(diarization, 'speaker_diarization', diarization)

        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            if turn.end - turn.start >= self.min_segment_duration:
                segments.append(SpeakerSegment(
                    speaker=speaker,
                    start=turn.start,
                    end=turn.end
                ))

        # Sort by start time
        segments.sort(key=lambda s: s.start)

        # Calculate speaker statistics
        speaker_stats = self._calculate_speaker_stats(segments, audio_path)

        # Get audio duration
        import librosa
        audio_duration = librosa.get_duration(path=audio_path)

        self.logger.info(f"Found {len(segments)} segments from {len(speaker_stats)} speakers")

        return DiarizationResult(
            segments=segments,
            num_speakers=len(speaker_stats),
            speaker_stats=speaker_stats,
            audio_duration=audio_duration
        )

    def diarize_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        num_speakers: Optional[int] = None
    ) -> DiarizationResult:
        """
        Perform speaker diarization on audio array.

        Args:
            audio: Audio samples (mono float32)
            sample_rate: Sample rate in Hz
            num_speakers: Override default number of speakers

        Returns:
            DiarizationResult with speaker segments
        """
        self._load_pipeline()

        import torch

        n_speakers = num_speakers or self.num_speakers

        self.logger.info("Diarizing audio array...")

        # Convert to torch tensor
        waveform = torch.from_numpy(audio).float().unsqueeze(0)

        # Create audio dict for pyannote
        audio_dict = {
            "waveform": waveform,
            "sample_rate": sample_rate
        }

        # Run diarization
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diarization = self._pipeline(
                audio_dict,
                num_speakers=n_speakers
            )

        # Convert to segments
        # Handle pyannote-audio 4.x DiarizeOutput vs 3.x Annotation
        annotation = getattr(diarization, 'speaker_diarization', diarization)

        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            if turn.end - turn.start >= self.min_segment_duration:
                segments.append(SpeakerSegment(
                    speaker=speaker,
                    start=turn.start,
                    end=turn.end
                ))

        # Sort by start time
        segments.sort(key=lambda s: s.start)

        # Calculate speaker statistics from array
        speaker_stats = self._calculate_speaker_stats_from_array(segments, audio, sample_rate)

        audio_duration = len(audio) / sample_rate

        self.logger.info(f"Found {len(segments)} segments from {len(speaker_stats)} speakers")

        return DiarizationResult(
            segments=segments,
            num_speakers=len(speaker_stats),
            speaker_stats=speaker_stats,
            audio_duration=audio_duration
        )

    def _calculate_speaker_stats(
        self,
        segments: List[SpeakerSegment],
        audio_path: str
    ) -> Dict[str, dict]:
        """Calculate statistics for each speaker from file."""
        import librosa

        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        return self._calculate_speaker_stats_from_array(segments, audio, sr)

    def _calculate_speaker_stats_from_array(
        self,
        segments: List[SpeakerSegment],
        audio: np.ndarray,
        sample_rate: int
    ) -> Dict[str, dict]:
        """Calculate statistics for each speaker from array."""
        stats = {}

        for segment in segments:
            speaker = segment.speaker

            if speaker not in stats:
                stats[speaker] = {
                    "total_duration": 0.0,
                    "num_segments": 0,
                    "rms_values": [],
                    "avg_rms": 0.0,
                    "avg_rms_db": 0.0,
                    "is_quiet_speaker": False
                }

            # Extract segment audio
            start_sample = int(segment.start * sample_rate)
            end_sample = int(segment.end * sample_rate)
            segment_audio = audio[start_sample:end_sample]

            # Calculate RMS
            if len(segment_audio) > 0:
                rms = np.sqrt(np.mean(segment_audio ** 2))
                stats[speaker]["rms_values"].append(rms)

            stats[speaker]["total_duration"] += segment.duration
            stats[speaker]["num_segments"] += 1

        # Calculate average RMS and identify quiet speaker
        rms_by_speaker = {}
        for speaker, s in stats.items():
            if s["rms_values"]:
                # Weighted average by segment duration
                avg_rms = np.mean(s["rms_values"])
                s["avg_rms"] = float(avg_rms)
                s["avg_rms_db"] = float(20 * np.log10(avg_rms + 1e-10))
                rms_by_speaker[speaker] = avg_rms
            del s["rms_values"]  # Don't need this in output

        # Mark quiet speaker
        if len(rms_by_speaker) >= 2:
            min_speaker = min(rms_by_speaker, key=rms_by_speaker.get)
            max_rms = max(rms_by_speaker.values())
            min_rms = rms_by_speaker[min_speaker]

            # If difference is > 2dB, mark as quiet (lowered from 6dB for better WER)
            if max_rms > 0 and min_rms > 0:
                diff_db = 20 * np.log10(max_rms / min_rms)
                if diff_db > 2:
                    stats[min_speaker]["is_quiet_speaker"] = True
                    stats[min_speaker]["volume_diff_db"] = float(diff_db)
                    self.logger.info(
                        f"Identified quiet speaker: {min_speaker} "
                        f"({stats[min_speaker]['avg_rms_db']:.1f}dB, "
                        f"{diff_db:.1f}dB quieter)"
                    )

        return stats

    def get_speaker_audio(
        self,
        audio: np.ndarray,
        segments: List[SpeakerSegment],
        speaker: str,
        sample_rate: int = 16000,
        padding: float = 0.1
    ) -> np.ndarray:
        """
        Extract audio for a specific speaker.

        Args:
            audio: Full audio array
            segments: Diarization segments
            speaker: Speaker label to extract
            sample_rate: Sample rate
            padding: Padding around segments in seconds

        Returns:
            Audio array with only the specified speaker
        """
        speaker_segments = [s for s in segments if s.speaker == speaker]

        if not speaker_segments:
            return np.array([], dtype=np.float32)

        # Create output array with silence
        output = np.zeros_like(audio)

        for seg in speaker_segments:
            start_sample = max(0, int((seg.start - padding) * sample_rate))
            end_sample = min(len(audio), int((seg.end + padding) * sample_rate))
            output[start_sample:end_sample] = audio[start_sample:end_sample]

        return output

    def boost_quiet_speaker_diarized(
        self,
        audio: np.ndarray,
        diarization: DiarizationResult,
        sample_rate: int = 16000,
        target_diff_db: float = 3.0,
        max_boost_db: float = 20.0
    ) -> np.ndarray:
        """
        Boost the quiet speaker based on diarization.

        Uses diarization to precisely identify quiet speaker segments
        and boost them to match the louder speaker.

        Args:
            audio: Input audio
            diarization: DiarizationResult from diarize()
            sample_rate: Sample rate
            target_diff_db: Target volume difference (3dB = barely noticeable)
            max_boost_db: Maximum boost to apply

        Returns:
            Audio with boosted quiet speaker
        """
        # Find quiet speaker
        quiet_speaker = None
        volume_diff = 0

        for speaker, stats in diarization.speaker_stats.items():
            if stats.get("is_quiet_speaker", False):
                quiet_speaker = speaker
                volume_diff = stats.get("volume_diff_db", 0)
                break

        if quiet_speaker is None:
            self.logger.info("No quiet speaker identified, returning original audio")
            return audio

        # Calculate boost needed to equalize speaker volumes
        boost_db = min(volume_diff - target_diff_db, max_boost_db)
        boost_db = max(boost_db, 0)
        boost_linear = 10 ** (boost_db / 20)

        self.logger.info(
            f"Boosting {quiet_speaker} by {boost_db:.1f}dB "
            f"(was {volume_diff:.1f}dB quieter, target diff: {target_diff_db:.1f}dB)"
        )

        # Apply boost to quiet speaker segments
        output = audio.copy()

        for seg in diarization.segments:
            if seg.speaker == quiet_speaker:
                start_sample = int(seg.start * sample_rate)
                end_sample = int(seg.end * sample_rate)

                # Apply boost with soft edges to prevent clicks
                segment_len = end_sample - start_sample
                if segment_len > 0:
                    # Create smooth gain envelope
                    fade_samples = min(int(0.01 * sample_rate), segment_len // 4)
                    gain = np.ones(segment_len) * boost_linear

                    # Fade in
                    if fade_samples > 0:
                        gain[:fade_samples] = np.linspace(1.0, boost_linear, fade_samples)
                        gain[-fade_samples:] = np.linspace(boost_linear, 1.0, fade_samples)

                    output[start_sample:end_sample] *= gain

        # Prevent clipping
        max_val = np.abs(output).max()
        if max_val > 0.95:
            output *= 0.95 / max_val

        return output.astype(np.float32)

    def unload(self):
        """Unload pipeline to free memory."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None

            import gc
            gc.collect()

            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                try:
                    torch.mps.empty_cache()
                except AttributeError:
                    pass


class EnergyBasedDiarizer:
    """
    Fallback energy-based speaker diarization.

    Uses energy patterns to identify speaker changes when
    pyannote is not available. Less accurate but works without
    additional dependencies.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_segment_duration: float = 1.0,
        silence_threshold: float = 0.01
    ):
        """
        Initialize EnergyBasedDiarizer.

        Args:
            sample_rate: Sample rate in Hz
            min_segment_duration: Minimum segment duration
            silence_threshold: RMS threshold for silence
        """
        self.sample_rate = sample_rate
        self.min_segment_duration = min_segment_duration
        self.silence_threshold = silence_threshold
        self.logger = get_logger(self.__class__.__name__)

    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int = 2
    ) -> DiarizationResult:
        """
        Perform energy-based diarization.

        This is a simple approach that:
        1. Finds speech segments using energy
        2. Clusters segments by energy level (quiet vs loud speaker)

        Args:
            audio: Audio samples
            num_speakers: Expected number of speakers

        Returns:
            DiarizationResult
        """
        self.logger.info("Using energy-based diarization (fallback)")

        # Find speech segments
        frame_size = int(0.025 * self.sample_rate)  # 25ms
        hop_size = int(0.010 * self.sample_rate)    # 10ms

        n_frames = (len(audio) - frame_size) // hop_size + 1
        energies = np.zeros(n_frames)

        for i in range(n_frames):
            start = i * hop_size
            frame = audio[start:start + frame_size]
            energies[i] = np.sqrt(np.mean(frame ** 2))

        # Find speech vs silence
        is_speech = energies > self.silence_threshold

        # Smooth with median filter
        from scipy import signal
        is_speech = signal.medfilt(is_speech.astype(np.float32), kernel_size=31) > 0.5

        # Find speech segments
        raw_segments = []
        in_speech = False
        start_frame = 0

        for i, speech in enumerate(is_speech):
            if speech and not in_speech:
                start_frame = i
                in_speech = True
            elif not speech and in_speech:
                start_time = start_frame * hop_size / self.sample_rate
                end_time = i * hop_size / self.sample_rate
                if end_time - start_time >= self.min_segment_duration:
                    # Calculate segment energy
                    seg_start = start_frame * hop_size
                    seg_end = i * hop_size
                    seg_energy = np.sqrt(np.mean(audio[seg_start:seg_end] ** 2))
                    raw_segments.append((start_time, end_time, seg_energy))
                in_speech = False

        # Handle trailing segment
        if in_speech:
            start_time = start_frame * hop_size / self.sample_rate
            end_time = len(audio) / self.sample_rate
            if end_time - start_time >= self.min_segment_duration:
                seg_start = start_frame * hop_size
                seg_energy = np.sqrt(np.mean(audio[seg_start:] ** 2))
                raw_segments.append((start_time, end_time, seg_energy))

        if not raw_segments:
            return DiarizationResult(
                segments=[],
                num_speakers=0,
                speaker_stats={},
                audio_duration=len(audio) / self.sample_rate
            )

        # Cluster by energy into 2 groups (quiet vs loud speaker)
        segment_energies = np.array([s[2] for s in raw_segments])
        median_energy = np.median(segment_energies)

        segments = []
        for start, end, energy in raw_segments:
            speaker = "SPEAKER_00" if energy < median_energy else "SPEAKER_01"
            segments.append(SpeakerSegment(
                speaker=speaker,
                start=start,
                end=end
            ))

        # Calculate stats
        speaker_stats = {}
        for seg in segments:
            if seg.speaker not in speaker_stats:
                speaker_stats[seg.speaker] = {
                    "total_duration": 0.0,
                    "num_segments": 0,
                    "rms_values": []
                }

            start_sample = int(seg.start * self.sample_rate)
            end_sample = int(seg.end * self.sample_rate)
            rms = np.sqrt(np.mean(audio[start_sample:end_sample] ** 2))

            speaker_stats[seg.speaker]["total_duration"] += seg.duration
            speaker_stats[seg.speaker]["num_segments"] += 1
            speaker_stats[seg.speaker]["rms_values"].append(rms)

        # Finalize stats
        for speaker, stats in speaker_stats.items():
            if stats["rms_values"]:
                avg_rms = np.mean(stats["rms_values"])
                stats["avg_rms"] = float(avg_rms)
                stats["avg_rms_db"] = float(20 * np.log10(avg_rms + 1e-10))
            del stats["rms_values"]

        # Mark quiet speaker
        if len(speaker_stats) == 2:
            speakers = list(speaker_stats.keys())
            if speaker_stats[speakers[0]]["avg_rms"] < speaker_stats[speakers[1]]["avg_rms"]:
                quiet = speakers[0]
            else:
                quiet = speakers[1]

            diff_db = abs(
                speaker_stats[speakers[0]]["avg_rms_db"] -
                speaker_stats[speakers[1]]["avg_rms_db"]
            )
            if diff_db > 6:
                speaker_stats[quiet]["is_quiet_speaker"] = True
                speaker_stats[quiet]["volume_diff_db"] = diff_db

        return DiarizationResult(
            segments=segments,
            num_speakers=len(speaker_stats),
            speaker_stats=speaker_stats,
            audio_duration=len(audio) / self.sample_rate
        )
