"""
Merges dual transcripts using OpenAI GPT-4o.
"""
import os
from dataclasses import dataclass
from typing import Optional
from openai import OpenAI

from ..transcription.dual_transcriber import DualTranscriptResult
from ..utils.logger import get_logger, console
from .prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    ANALYSIS_PROMPT,
    CORRECTION_PROMPT,
    SUMMARY_PROMPT,
    THOROUGH_MERGE_PROMPT
)


@dataclass
class MergedTranscript:
    """Final merged transcript result."""
    transcript: str  # Merged and formatted transcript
    whisper_v3_original: str  # Original Whisper V3 output
    hindi2hinglish_original: str  # Original Hindi2Hinglish output
    audio_duration: float  # Audio duration in seconds
    summary: Optional[str] = None  # Optional summary


@dataclass
class CallAnalysis:
    """Analysis result for a sales call."""
    transcript: str  # The transcript that was analyzed
    analysis: str  # Full analysis text
    quality_score: Optional[int] = None  # 1-10 quality score
    outcome: Optional[str] = None  # Call outcome


class OpenAIMerger:
    """
    Merges dual Whisper transcripts using OpenAI models.

    Identifies speakers (Caller vs Assigned Counselor) and
    corrects transcription errors using context from both models.
    """

    # Best models for merging (in order of preference)
    MERGE_MODELS = [
        "o1",                    # Best reasoning for accurate merging
        "o1-mini",               # Faster reasoning model
        "gpt-5.2",               # Best for thorough merging - zero info loss
        "gpt-5.2-thinking",      # More reasoning for complex cases
        "gpt-4o-2024-11-20",     # Latest GPT-4o
        "gpt-4o",                # Standard fast merging
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-2024-11-20",
        temperature: float = 0.2,
        max_tokens: int = 16000,
        thorough: bool = True
    ):
        """
        Initialize OpenAIMerger.

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: OpenAI model to use (o1 for best accuracy, gpt-4o for fast)
            temperature: Generation temperature (lower = more deterministic)
            max_tokens: Maximum tokens in response
            thorough: Use thorough merging mode (ensures zero info loss) - default True
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. "
                "Set OPENAI_API_KEY environment variable or pass api_key parameter."
            )

        self.model = model
        # Enable thorough mode for advanced models
        self.thorough = thorough or model.startswith("gpt-5") or model.startswith("o1")
        # o1 models don't support temperature, GPT-5.2 works well with 0.3
        self.temperature = 0.3 if model.startswith("gpt-5") else temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=self.api_key)
        self.logger = get_logger(self.__class__.__name__)

    def _is_reasoning_model(self) -> bool:
        """Check if current model is an o1 reasoning model."""
        return self.model.startswith("o1")

    def merge(self, dual_result: DualTranscriptResult, metadata: Optional[dict] = None) -> MergedTranscript:
        """
        Merge dual transcripts into final conversation.

        Args:
            dual_result: Output from DualTranscriber
            metadata: Optional call metadata dict with fields like:
                - ownerEmail: Counselor email
                - callType: inbound/outbound
                - callDuration: Duration in seconds
                - callDurationFormatted: "20m 2s"
                - disposition: Call outcome
                - callNote: Any notes

        Returns:
            MergedTranscript with formatted conversation
        """
        mode_str = "thorough" if self.thorough else "standard"
        self.logger.info(f"Merging transcripts with OpenAI {self.model} ({mode_str} mode)")
        console.print(f"[dim]Merging transcripts with {self.model} ({mode_str} mode)...[/dim]")

        # Format metadata for prompt
        if metadata:
            metadata_str = self._format_metadata(metadata)
        else:
            metadata_str = "No metadata available"

        # Use thorough prompt for advanced models or when thorough mode is enabled
        # o1 models MUST use user-only messages (no system prompt)
        if self.thorough or self._is_reasoning_model():
            user_prompt = THOROUGH_MERGE_PROMPT.format(
                whisper_v3_transcript=dual_result.whisper_v3.text,
                hindi2hinglish_transcript=dual_result.hindi2hinglish.text,
                audio_duration=dual_result.whisper_v3.duration,
                call_metadata=metadata_str
            )
            # For thorough/o1 mode, no system prompt - it's all in user prompt
            messages = [{"role": "user", "content": user_prompt}]
        else:
            user_prompt = USER_PROMPT_TEMPLATE.format(
                whisper_v3_transcript=dual_result.whisper_v3.text,
                hindi2hinglish_transcript=dual_result.hindi2hinglish.text,
                audio_duration=dual_result.whisper_v3.duration
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]

        # Call OpenAI API with model-appropriate parameters
        if self._is_reasoning_model():
            # o1 models: no temperature, use max_completion_tokens
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=self.max_tokens
            )
        elif self.model.startswith("gpt-5"):
            # GPT-5.x models use max_completion_tokens
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens
            )
        else:
            # Standard GPT-4o models
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

        merged_text = response.choices[0].message.content

        self.logger.info("Merge complete")
        if self.thorough:
            console.print(f"[green]DONE[/green] Thorough transcript merge complete (zero info loss mode)")
        else:
            console.print("[green]DONE[/green] Transcript merge complete")

        return MergedTranscript(
            transcript=merged_text,
            whisper_v3_original=dual_result.whisper_v3.text,
            hindi2hinglish_original=dual_result.hindi2hinglish.text,
            audio_duration=dual_result.whisper_v3.duration
        )

    def _format_metadata(self, metadata: dict) -> str:
        """Format call metadata for the prompt."""
        lines = []

        # Extract counselor name from email
        if metadata.get('ownerEmail'):
            email = metadata['ownerEmail']
            name = email.split('@')[0].replace('.', ' ').title()
            lines.append(f"- Counselor: {name} ({email})")

        if metadata.get('callType'):
            lines.append(f"- Call Type: {metadata['callType'].upper()}")

        if metadata.get('callDurationFormatted'):
            lines.append(f"- Call Duration: {metadata['callDurationFormatted']}")
        elif metadata.get('callDuration'):
            mins = metadata['callDuration'] // 60
            secs = metadata['callDuration'] % 60
            lines.append(f"- Call Duration: {mins}m {secs}s")

        if metadata.get('callStartTime'):
            lines.append(f"- Call Time: {metadata['callStartTime']}")

        if metadata.get('disposition'):
            lines.append(f"- Disposition: {metadata['disposition']}")

        if metadata.get('subDisposition'):
            lines.append(f"- Sub-Disposition: {metadata['subDisposition']}")

        if metadata.get('callNote'):
            lines.append(f"- Call Note: {metadata['callNote']}")

        if metadata.get('callStatus'):
            lines.append(f"- Call Status: {metadata['callStatus']}")

        return '\n'.join(lines) if lines else "No metadata available"

    def analyze_call(
        self,
        transcript: str,
        duration: float
    ) -> CallAnalysis:
        """
        Analyze a sales call transcript.

        Args:
            transcript: The transcript to analyze
            duration: Call duration in seconds

        Returns:
            CallAnalysis with insights
        """
        self.logger.info("Analyzing call with GPT-4o")

        prompt = ANALYSIS_PROMPT.format(
            transcript=transcript,
            duration=duration
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a sales call analyst."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=2000
        )

        analysis = response.choices[0].message.content

        return CallAnalysis(
            transcript=transcript,
            analysis=analysis
        )

    def correct_transcript(self, transcript: str) -> str:
        """
        Correct errors in a transcript.

        Args:
            transcript: Transcript to correct

        Returns:
            Corrected transcript
        """
        self.logger.info("Correcting transcript with GPT-4o")

        prompt = CORRECTION_PROMPT.format(transcript=transcript)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a transcript editor for sales calls."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=4000
        )

        return response.choices[0].message.content

    def summarize_call(self, transcript: str, duration: float) -> str:
        """
        Generate a summary of a call.

        Args:
            transcript: The transcript to summarize
            duration: Call duration

        Returns:
            Summary text
        """
        self.logger.info("Summarizing call with GPT-4o")

        prompt = SUMMARY_PROMPT.format(
            transcript=transcript,
            duration=duration
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a sales call summarizer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )

        return response.choices[0].message.content

    def merge_and_analyze(
        self,
        dual_result: DualTranscriptResult
    ) -> tuple:
        """
        Merge transcripts and analyze the call.

        Args:
            dual_result: Output from DualTranscriber

        Returns:
            Tuple of (MergedTranscript, CallAnalysis)
        """
        # First merge
        merged = self.merge(dual_result)

        # Then analyze
        analysis = self.analyze_call(
            merged.transcript,
            merged.audio_duration
        )

        return merged, analysis

    def process_single_transcript(
        self,
        transcript: str,
        duration: float
    ) -> dict:
        """
        Process a single transcript (correct, analyze, summarize).

        Args:
            transcript: Raw transcript text
            duration: Duration in seconds

        Returns:
            Dictionary with corrected transcript, analysis, and summary
        """
        corrected = self.correct_transcript(transcript)
        analysis = self.analyze_call(corrected, duration)
        summary = self.summarize_call(corrected, duration)

        return {
            "corrected_transcript": corrected,
            "analysis": analysis.analysis,
            "summary": summary
        }
