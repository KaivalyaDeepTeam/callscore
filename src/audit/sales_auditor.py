"""
Sales Auditor - Main orchestrator for call quality audit.

Uses OpenAI GPT-4o to analyze sales call transcripts and generate:
1. RAZT (Red Alert / Zero Tolerance) violation detection
2. Quality Scorecard (21 parameters, 100 points)

Production-ready with:
- Circuit breaker for OpenAI API
- Retry logic with exponential backoff
- Structured error handling
"""

import os
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from openai import OpenAI, APIError, RateLimitError as OpenAIRateLimitError, APITimeoutError

from .razt_detector import RAZTResult, RAZTViolation
from .quality_scorer import QualityScorecard, ParameterScore, QUALITY_PARAMETERS
from .audit_prompts import COMBINED_AUDIT_PROMPT
from ..utils.logger import get_logger, console

# Import circuit breaker (with fallback for standalone usage)
try:
    from api.services.circuit_breaker import get_openai_circuit_breaker, CircuitBreakerOpenError
    from api.exceptions import OpenAIError as CallScoreOpenAIError
    CIRCUIT_BREAKER_AVAILABLE = True
except ImportError:
    CIRCUIT_BREAKER_AVAILABLE = False
    CircuitBreakerOpenError = Exception  # Fallback
    CallScoreOpenAIError = Exception  # Fallback


@dataclass
class AuditResult:
    """Complete audit result for a sales call."""
    razt: RAZTResult
    quality: QualityScorecard
    overall_recommendation: str = "Pass"
    priority_actions: list = field(default_factory=list)
    raw_response: Optional[str] = None
    model_used: str = "gpt-4o"
    audio_file: str = ""
    transcript_preview: str = ""

    @property
    def passed(self) -> bool:
        """Check if call passed audit (no ZT violations and score >= 60)."""
        return not self.razt.has_zt_violation and self.quality.total_score >= 60

    @property
    def needs_coaching(self) -> bool:
        """Check if SE needs coaching (RA violations or score 60-75)."""
        return (self.razt.has_ra_violation or
                (60 <= self.quality.total_score < 75))

    def to_dict(self) -> dict:
        return {
            "audio_file": self.audio_file,
            "transcript_preview": self.transcript_preview[:200] + "..." if len(self.transcript_preview) > 200 else self.transcript_preview,
            "razt": self.razt.to_dict(),
            "quality": self.quality.to_dict(),
            "overall_recommendation": self.overall_recommendation,
            "priority_actions": self.priority_actions,
            "model_used": self.model_used,
            "passed": self.passed,
            "needs_coaching": self.needs_coaching
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class SalesAuditor:
    """
    Audits sales calls using OpenAI GPT-4o.

    Analyzes transcripts for:
    1. RAZT violations (compliance issues)
    2. Quality scoring (21 parameters)
    """

    # Best OpenAI models for audit scoring (in order of preference)
    BEST_MODELS = [
        "gpt-5.2",               # Latest and most capable
        "gpt-5.2-thinking",      # More reasoning for complex cases
        "o1",                    # Best reasoning model
        "gpt-4o-2024-11-20",     # Latest GPT-4o
        "gpt-4o",                # Standard GPT-4o
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "o1",  # Use best reasoning model by default
        temperature: float = 1.0,  # o1 requires temperature=1
        max_tokens: int = 16000  # Large context for detailed audits
    ):
        """
        Initialize SalesAuditor.

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: OpenAI model to use ("o1" for reasoning, "gpt-5.2" for latest)
            temperature: Generation temperature (o1 requires 1.0)
            max_tokens: Maximum tokens in response
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. "
                "Set OPENAI_API_KEY environment variable or pass api_key parameter."
            )

        self.model = model
        # o1 model requires temperature=1, gpt-5.2 works well with 0.3, others use low temperature
        if model.startswith("o1"):
            self.temperature = 1.0
        elif model.startswith("gpt-5"):
            self.temperature = 0.3
        else:
            self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=self.api_key)
        self.logger = get_logger(self.__class__.__name__)

    def audit(
        self,
        transcript: str,
        audio_file: str = "",
        call_duration: Optional[float] = None,
        call_outcome: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> AuditResult:
        """
        Audit a sales call transcript.

        Args:
            transcript: The merged transcript text
            audio_file: Source audio file name
            call_duration: Call duration in seconds
            call_outcome: Known call outcome (if any)
            metadata: Call metadata dict for disposition verification

        Returns:
            AuditResult with RAZT and quality scores
        """
        self.logger.info(f"Starting audit with {self.model}")
        console.print(f"[dim]Auditing call with {self.model}...[/dim]")

        # Format metadata for disposition verification
        metadata_str = self._format_metadata_for_audit(metadata)

        # Build the prompt
        prompt = COMBINED_AUDIT_PROMPT.format(
            transcript=transcript,
            call_metadata=metadata_str
        )

        # Call OpenAI API with circuit breaker and retry logic
        raw_response = self._call_openai_with_retry(prompt)
        self.logger.info(f"Received audit response from {self.model}")

        # Parse the response
        result = self._parse_response(raw_response, audio_file, transcript)
        result.raw_response = raw_response

        console.print(f"[green]DONE[/green] Audit complete - Score: {result.quality.total_score}/100 ({result.quality.grade})")

        if result.razt.has_zt_violation:
            console.print(f"[red]ALERT: ZERO TOLERANCE VIOLATION DETECTED[/red]")
        elif result.razt.has_ra_violation:
            console.print(f"[yellow]WARNING: Red Alert violation detected[/yellow]")

        return result

    def _call_openai_with_retry(
        self,
        prompt: str,
        max_retries: int = 3,
        base_delay: float = 1.0
    ) -> str:
        """
        Call OpenAI API with circuit breaker and exponential backoff retry.

        Args:
            prompt: The prompt to send
            max_retries: Maximum number of retries
            base_delay: Base delay for exponential backoff

        Returns:
            Raw response content from OpenAI
        """
        last_exception = None

        for attempt in range(max_retries + 1):
            try:
                # Check circuit breaker if available
                if CIRCUIT_BREAKER_AVAILABLE:
                    breaker = get_openai_circuit_breaker()
                    if breaker.state.value == "open":
                        reset_time = breaker.get_reset_time()
                        raise CircuitBreakerOpenError("openai", reset_time)

                response = self._make_openai_request(prompt)

                # Record success with circuit breaker
                if CIRCUIT_BREAKER_AVAILABLE:
                    breaker._record_success()

                return response.choices[0].message.content

            except OpenAIRateLimitError as e:
                last_exception = e
                if CIRCUIT_BREAKER_AVAILABLE:
                    get_openai_circuit_breaker()._record_failure(e)

                # Extract retry-after header if available
                retry_after = getattr(e, 'retry_after', None) or (base_delay * (2 ** attempt))
                self.logger.warning(
                    f"OpenAI rate limit hit (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying in {retry_after}s"
                )
                if attempt < max_retries:
                    time.sleep(retry_after)
                    continue
                raise

            except APITimeoutError as e:
                last_exception = e
                if CIRCUIT_BREAKER_AVAILABLE:
                    get_openai_circuit_breaker()._record_failure(e)

                self.logger.warning(
                    f"OpenAI timeout (attempt {attempt + 1}/{max_retries + 1})"
                )
                if attempt < max_retries:
                    time.sleep(base_delay * (2 ** attempt))
                    continue
                raise

            except APIError as e:
                last_exception = e
                if CIRCUIT_BREAKER_AVAILABLE:
                    get_openai_circuit_breaker()._record_failure(e)

                # Only retry on 5xx errors
                if hasattr(e, 'status_code') and 500 <= e.status_code < 600:
                    self.logger.warning(
                        f"OpenAI server error {e.status_code} "
                        f"(attempt {attempt + 1}/{max_retries + 1})"
                    )
                    if attempt < max_retries:
                        time.sleep(base_delay * (2 ** attempt))
                        continue
                raise

            except CircuitBreakerOpenError:
                raise

            except Exception as e:
                last_exception = e
                self.logger.error(f"Unexpected error calling OpenAI: {e}")
                raise

        # If we get here, all retries failed
        raise last_exception

    def _make_openai_request(self, prompt: str):
        """Make the actual OpenAI API request."""
        is_o1_model = self.model.startswith("o1")
        is_gpt5_model = self.model.startswith("gpt-5")

        if is_o1_model:
            prompt_with_json = prompt + "\n\nIMPORTANT: Return your response as valid JSON only. No markdown, no explanations outside the JSON."
            return self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt_with_json}],
                max_completion_tokens=self.max_tokens
            )
        elif is_gpt5_model:
            return self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )
        else:
            return self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )

    def _parse_response(
        self,
        raw_response: str,
        audio_file: str,
        transcript: str
    ) -> AuditResult:
        """Parse OpenAI response into AuditResult."""
        data = None

        # Clean up response - remove markdown code blocks if present
        cleaned_response = raw_response.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response[7:]
        elif cleaned_response.startswith("```"):
            cleaned_response = cleaned_response[3:]
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3]
        cleaned_response = cleaned_response.strip()

        try:
            data = json.loads(cleaned_response)
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse JSON response: {e}")
            # Try to extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', raw_response)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

        # Handle double-encoded JSON (string containing JSON)
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                pass

        # Final check - must be a dict
        if not isinstance(data, dict):
            self.logger.error(f"Data type after parsing: {type(data)}")
            self.logger.error(f"Data value: {str(data)[:500] if data else 'None'}")
            self.logger.error(f"Raw response: {raw_response[:1000]}")
            raise ValueError(f"Could not parse audit response as JSON object. Type: {type(data)}")

        # Parse RAZT - handle case where razt might be a string
        razt_data = data.get("razt", {})
        if isinstance(razt_data, str):
            try:
                razt_data = json.loads(razt_data)
            except (json.JSONDecodeError, TypeError):
                razt_data = {}
        # Handle violations list
        violations_list = razt_data.get("violations", [])
        if isinstance(violations_list, str):
            try:
                violations_list = json.loads(violations_list)
            except (json.JSONDecodeError, TypeError):
                violations_list = []

        parsed_violations = []
        for v in violations_list:
            if isinstance(v, dict):
                parsed_violations.append(RAZTViolation(
                    category=v.get("category", "RA"),
                    violation_type=v.get("violation_type", "Unknown"),
                    evidence=v.get("evidence", ""),
                    timestamp=v.get("timestamp"),
                    severity=v.get("severity", "high"),
                    explanation=v.get("explanation", "")
                ))

        razt = RAZTResult(
            has_zt_violation=razt_data.get("has_zt_violation", False),
            has_ra_violation=razt_data.get("has_ra_violation", False),
            violations=parsed_violations,
            summary=razt_data.get("summary", "")
        )

        # Parse Quality Scorecard
        quality_data = data.get("quality", {})
        if isinstance(quality_data, str):
            try:
                quality_data = json.loads(quality_data)
            except (json.JSONDecodeError, TypeError):
                quality_data = {}
        parameters = []

        params_list = quality_data.get("parameters", [])
        if isinstance(params_list, str):
            try:
                params_list = json.loads(params_list)
            except (json.JSONDecodeError, TypeError):
                params_list = []

        for p in params_list:
            if isinstance(p, dict):
                parameters.append(ParameterScore(
                    id=p.get("id", 0),
                    name=p.get("name", ""),
                    max_score=p.get("max_score", 0),
                    score=p.get("score", 0),
                    verdict=p.get("verdict", "No Markdown"),
                    evidence=p.get("evidence", ""),
                    improvement=p.get("improvement")
                ))

        # If parameters are missing, create default structure
        if not parameters:
            parameters = self._create_default_parameters()

        # Handle strengths/improvements that might be strings
        strengths = quality_data.get("strengths", [])
        if isinstance(strengths, str):
            strengths = [strengths] if strengths else []
        improvements = quality_data.get("improvements", [])
        if isinstance(improvements, str):
            improvements = [improvements] if improvements else []

        quality = QualityScorecard(
            total_score=quality_data.get("total_score", 0),
            parameters=parameters,
            strengths=strengths,
            improvements=improvements,
            summary=quality_data.get("summary", "") if isinstance(quality_data.get("summary", ""), str) else ""
        )

        # Determine overall recommendation
        if razt.has_zt_violation:
            recommendation = "FAIL - Zero Tolerance Violation"
        elif razt.has_ra_violation:
            recommendation = "Coaching Required - Red Alert Violation"
        elif quality.total_score < 60:
            recommendation = "FAIL - Below Minimum Score"
        elif quality.total_score < 75:
            recommendation = "Coaching Required - Needs Improvement"
        else:
            recommendation = "Pass"

        # Handle priority_actions
        priority_actions = data.get("priority_actions", quality.improvements[:3])
        if isinstance(priority_actions, str):
            priority_actions = [priority_actions] if priority_actions else []
        elif not isinstance(priority_actions, list):
            priority_actions = quality.improvements[:3]

        # Handle overall_recommendation
        overall_rec = data.get("overall_recommendation", recommendation)
        if not isinstance(overall_rec, str):
            overall_rec = recommendation

        return AuditResult(
            razt=razt,
            quality=quality,
            overall_recommendation=overall_rec,
            priority_actions=priority_actions,
            model_used=self.model,
            audio_file=audio_file,
            transcript_preview=transcript[:500]
        )

    def _create_default_parameters(self) -> list:
        """Create default parameter structure if parsing fails."""
        return [
            ParameterScore(
                id=p["id"],
                name=p["name"],
                max_score=p["max_score"],
                score=0,
                verdict="Not Evaluated",
                evidence="Could not evaluate",
                improvement=None
            )
            for p in QUALITY_PARAMETERS
        ]

    def _format_metadata_for_audit(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Format call metadata for disposition verification in audit prompt."""
        if not metadata:
            return "No metadata available for disposition verification."

        lines = []

        # Disposition is the key field for verification
        if metadata.get('disposition'):
            lines.append(f"- DISPOSITION (marked by counselor): {metadata['disposition']}")

        if metadata.get('subDisposition'):
            lines.append(f"- Sub-Disposition: {metadata['subDisposition']}")

        # Additional context
        if metadata.get('callType'):
            lines.append(f"- Call Type: {metadata['callType'].upper()}")

        if metadata.get('callDurationFormatted'):
            lines.append(f"- Call Duration: {metadata['callDurationFormatted']}")
        elif metadata.get('callDuration'):
            mins = metadata['callDuration'] // 60
            secs = metadata['callDuration'] % 60
            lines.append(f"- Call Duration: {mins}m {secs}s")

        if metadata.get('ownerEmail'):
            email = metadata['ownerEmail']
            name = email.split('@')[0].replace('.', ' ').title()
            lines.append(f"- Counselor: {name}")

        if metadata.get('callNote'):
            lines.append(f"- Call Note: {metadata['callNote']}")

        if metadata.get('callStatus'):
            lines.append(f"- Call Status: {metadata['callStatus']}")

        if not lines:
            return "No metadata available for disposition verification."

        return '\n'.join(lines)

    def audit_batch(
        self,
        transcripts: Dict[str, str]
    ) -> Dict[str, AuditResult]:
        """
        Audit multiple transcripts.

        Args:
            transcripts: Dict mapping filename to transcript text

        Returns:
            Dict mapping filename to AuditResult
        """
        results = {}
        total = len(transcripts)

        for i, (filename, transcript) in enumerate(transcripts.items(), 1):
            console.print(f"\n[bold]Auditing {i}/{total}: {filename}[/bold]")
            try:
                results[filename] = self.audit(transcript, audio_file=filename)
            except Exception as e:
                self.logger.error(f"Failed to audit {filename}: {e}")
                console.print(f"[red]FAILED: Failed: {e}[/red]")

        return results

    def generate_summary_report(
        self,
        results: Dict[str, AuditResult]
    ) -> dict:
        """
        Generate summary report for batch audit.

        Args:
            results: Dict of audit results

        Returns:
            Summary statistics
        """
        total = len(results)
        if total == 0:
            return {"error": "No results to summarize"}

        passed = sum(1 for r in results.values() if r.passed)
        zt_violations = sum(1 for r in results.values() if r.razt.has_zt_violation)
        ra_violations = sum(1 for r in results.values() if r.razt.has_ra_violation)
        avg_score = sum(r.quality.total_score for r in results.values()) / total

        # Grade distribution
        grades = {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0}
        for r in results.values():
            grades[r.quality.grade] += 1

        # Common issues
        all_improvements = []
        for r in results.values():
            all_improvements.extend(r.quality.improvements)

        # Count frequency
        from collections import Counter
        common_issues = Counter(all_improvements).most_common(5)

        return {
            "total_calls": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total * 100, 1),
            "zt_violations": zt_violations,
            "ra_violations": ra_violations,
            "average_score": round(avg_score, 1),
            "grade_distribution": grades,
            "common_issues": [{"issue": issue, "count": count} for issue, count in common_issues]
        }
