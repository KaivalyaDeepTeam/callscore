"""
Customer Support Auditor - Main orchestrator for support call quality audit.

Uses OpenAI GPT-4o to analyze customer support call transcripts and generate:
1. RAZT (Red Alert / Zero Tolerance) violation detection
2. Quality Scorecard (20 parameters, 100 points)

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
from typing import Optional, Dict, Any, List
from openai import OpenAI, APIError, RateLimitError as OpenAIRateLimitError, APITimeoutError

from .razt_detector import RAZTResult, RAZTViolation
from .support_quality_scorer import SupportQualityScorecard, SupportParameterScore, SUPPORT_QUALITY_PARAMETERS
from .support_prompts import COMBINED_SUPPORT_AUDIT_PROMPT
from ..utils.logger import get_logger, console

# Import circuit breaker (with fallback for standalone usage)
try:
    from api.services.circuit_breaker import get_openai_circuit_breaker, CircuitBreakerOpenError
    from api.exceptions import OpenAIError as CallScoreOpenAIError
    CIRCUIT_BREAKER_AVAILABLE = True
except ImportError:
    CIRCUIT_BREAKER_AVAILABLE = False
    CircuitBreakerOpenError = Exception
    CallScoreOpenAIError = Exception


@dataclass
class SupportAuditResult:
    """Complete audit result for a customer support call."""
    razt: RAZTResult
    quality: SupportQualityScorecard
    overall_recommendation: str = "Pass"
    priority_actions: List[str] = field(default_factory=list)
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
        """Check if agent needs coaching (RA violations or score 60-75)."""
        return (self.razt.has_ra_violation or
                (60 <= self.quality.total_score < 75))

    @property
    def fcr_achieved(self) -> bool:
        """Check if First Call Resolution was achieved."""
        return self.quality.fcr_achieved

    def to_dict(self) -> dict:
        return {
            "audit_type": "customer_support",
            "audio_file": self.audio_file,
            "transcript_preview": self.transcript_preview[:200] + "..." if len(self.transcript_preview) > 200 else self.transcript_preview,
            "razt": self.razt.to_dict(),
            "quality": self.quality.to_dict(),
            "overall_recommendation": self.overall_recommendation,
            "priority_actions": self.priority_actions,
            "model_used": self.model_used,
            "passed": self.passed,
            "needs_coaching": self.needs_coaching,
            "fcr_achieved": self.fcr_achieved
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class CustomerSupportAuditor:
    """
    Audits customer support calls using OpenAI GPT-4o.

    Analyzes transcripts for:
    1. RAZT violations (compliance issues)
    2. Quality scoring (20 parameters for support)
    """

    BEST_MODELS = [
        "gpt-5.2",
        "gpt-5.2-thinking",
        "o1",
        "gpt-4o-2024-11-20",
        "gpt-4o",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "o1",
        temperature: float = 1.0,
        max_tokens: int = 16000
    ):
        """
        Initialize CustomerSupportAuditor.

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: OpenAI model to use
            temperature: Generation temperature
            max_tokens: Maximum tokens in response
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. "
                "Set OPENAI_API_KEY environment variable or pass api_key parameter."
            )

        self.model = model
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
        issue_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SupportAuditResult:
        """
        Audit a customer support call transcript.

        Args:
            transcript: The merged transcript text
            audio_file: Source audio file name
            call_duration: Call duration in seconds
            issue_type: Type of customer issue (if known)
            metadata: Call metadata dict

        Returns:
            SupportAuditResult with RAZT and quality scores
        """
        self.logger.info(f"Starting support audit with {self.model}")
        console.print(f"[dim]Auditing support call with {self.model}...[/dim]")

        metadata_str = self._format_metadata_for_audit(metadata, call_duration, issue_type)

        prompt = COMBINED_SUPPORT_AUDIT_PROMPT.format(
            transcript=transcript,
            call_metadata=metadata_str
        )

        raw_response = self._call_openai_with_retry(prompt)
        self.logger.info(f"Received audit response from {self.model}")

        result = self._parse_response(raw_response, audio_file, transcript)
        result.raw_response = raw_response

        console.print(f"[green]DONE[/green] Audit complete - Score: {result.quality.total_score}/100 ({result.quality.grade})")

        if result.quality.fcr_achieved:
            console.print(f"[green]FCR: First Call Resolution achieved[/green]")
        else:
            console.print(f"[yellow]FCR: First Call Resolution NOT achieved[/yellow]")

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
        """Call OpenAI API with circuit breaker and exponential backoff retry."""
        last_exception = None

        for attempt in range(max_retries + 1):
            try:
                if CIRCUIT_BREAKER_AVAILABLE:
                    breaker = get_openai_circuit_breaker()
                    if breaker.state.value == "open":
                        reset_time = breaker.get_reset_time()
                        raise CircuitBreakerOpenError("openai", reset_time)

                response = self._make_openai_request(prompt)

                if CIRCUIT_BREAKER_AVAILABLE:
                    breaker._record_success()

                return response.choices[0].message.content

            except OpenAIRateLimitError as e:
                last_exception = e
                if CIRCUIT_BREAKER_AVAILABLE:
                    get_openai_circuit_breaker()._record_failure(e)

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

        raise last_exception

    def _make_openai_request(self, prompt: str):
        """Make the actual OpenAI API request."""
        is_o1_model = self.model.startswith("o1")
        is_gpt5_model = self.model.startswith("gpt-5")

        if is_o1_model:
            prompt_with_json = prompt + "\n\nIMPORTANT: Return your response as valid JSON only."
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
    ) -> SupportAuditResult:
        """Parse OpenAI response into SupportAuditResult."""
        data = None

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
            json_match = re.search(r'\{[\s\S]*\}', raw_response)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                pass

        if not isinstance(data, dict):
            raise ValueError(f"Could not parse audit response as JSON object.")

        # Parse RAZT
        razt_data = data.get("razt", {})
        if isinstance(razt_data, str):
            try:
                razt_data = json.loads(razt_data)
            except (json.JSONDecodeError, TypeError):
                razt_data = {}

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
                parameters.append(SupportParameterScore(
                    id=p.get("id", 0),
                    name=p.get("name", ""),
                    max_score=p.get("max_score", 0),
                    score=p.get("score", 0),
                    verdict=p.get("verdict", "No Markdown"),
                    evidence=p.get("evidence", ""),
                    improvement=p.get("improvement")
                ))

        if not parameters:
            parameters = self._create_default_parameters()

        strengths = quality_data.get("strengths", [])
        if isinstance(strengths, str):
            strengths = [strengths] if strengths else []
        improvements = quality_data.get("improvements", [])
        if isinstance(improvements, str):
            improvements = [improvements] if improvements else []

        quality = SupportQualityScorecard(
            total_score=quality_data.get("total_score", 0),
            parameters=parameters,
            strengths=strengths,
            improvements=improvements,
            summary=quality_data.get("summary", "") if isinstance(quality_data.get("summary", ""), str) else "",
            fcr_achieved=quality_data.get("fcr_achieved", False),
            csat_prediction=quality_data.get("csat_prediction", "Neutral")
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

        priority_actions = data.get("priority_actions", quality.improvements[:3])
        if isinstance(priority_actions, str):
            priority_actions = [priority_actions] if priority_actions else []
        elif not isinstance(priority_actions, list):
            priority_actions = quality.improvements[:3]

        overall_rec = data.get("overall_recommendation", recommendation)
        if not isinstance(overall_rec, str):
            overall_rec = recommendation

        return SupportAuditResult(
            razt=razt,
            quality=quality,
            overall_recommendation=overall_rec,
            priority_actions=priority_actions,
            model_used=self.model,
            audio_file=audio_file,
            transcript_preview=transcript[:500]
        )

    def _create_default_parameters(self) -> List[SupportParameterScore]:
        """Create default parameter structure if parsing fails."""
        return [
            SupportParameterScore(
                id=p["id"],
                name=p["name"],
                max_score=p["max_score"],
                score=0,
                verdict="Not Evaluated",
                evidence="Could not evaluate",
                improvement=None
            )
            for p in SUPPORT_QUALITY_PARAMETERS
        ]

    def _format_metadata_for_audit(
        self,
        metadata: Optional[Dict[str, Any]],
        call_duration: Optional[float],
        issue_type: Optional[str]
    ) -> str:
        """Format call metadata for audit prompt."""
        lines = []

        if call_duration:
            mins = int(call_duration // 60)
            secs = int(call_duration % 60)
            lines.append(f"- Call Duration: {mins}m {secs}s")

        if issue_type:
            lines.append(f"- Issue Type: {issue_type}")

        if metadata:
            if metadata.get('disposition'):
                lines.append(f"- Disposition: {metadata['disposition']}")

            if metadata.get('ticket_id'):
                lines.append(f"- Ticket ID: {metadata['ticket_id']}")

            if metadata.get('category'):
                lines.append(f"- Category: {metadata['category']}")

            if metadata.get('subcategory'):
                lines.append(f"- Subcategory: {metadata['subcategory']}")

            if metadata.get('agent_name'):
                lines.append(f"- Agent: {metadata['agent_name']}")

            if metadata.get('customer_type'):
                lines.append(f"- Customer Type: {metadata['customer_type']}")

            if metadata.get('priority'):
                lines.append(f"- Priority: {metadata['priority']}")

            if metadata.get('resolution_status'):
                lines.append(f"- Resolution Status: {metadata['resolution_status']}")

        if not lines:
            return "No metadata available."

        return '\n'.join(lines)

    def audit_batch(
        self,
        transcripts: Dict[str, str]
    ) -> Dict[str, SupportAuditResult]:
        """
        Audit multiple support transcripts.

        Args:
            transcripts: Dict mapping filename to transcript text

        Returns:
            Dict mapping filename to SupportAuditResult
        """
        results = {}
        total = len(transcripts)

        for i, (filename, transcript) in enumerate(transcripts.items(), 1):
            console.print(f"\n[bold]Auditing {i}/{total}: {filename}[/bold]")
            try:
                results[filename] = self.audit(transcript, audio_file=filename)
            except Exception as e:
                self.logger.error(f"Failed to audit {filename}: {e}")
                console.print(f"[red]FAILED: {e}[/red]")

        return results

    def generate_summary_report(
        self,
        results: Dict[str, SupportAuditResult]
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
        fcr_count = sum(1 for r in results.values() if r.fcr_achieved)

        grades = {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0}
        for r in results.values():
            grades[r.quality.grade] += 1

        csat_predictions = {"Satisfied": 0, "Neutral": 0, "Dissatisfied": 0}
        for r in results.values():
            pred = r.quality.csat_prediction
            if pred in csat_predictions:
                csat_predictions[pred] += 1

        all_improvements = []
        for r in results.values():
            all_improvements.extend(r.quality.improvements)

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
            "fcr_rate": round(fcr_count / total * 100, 1),
            "fcr_count": fcr_count,
            "grade_distribution": grades,
            "csat_prediction_distribution": csat_predictions,
            "common_issues": [{"issue": issue, "count": count} for issue, count in common_issues]
        }
