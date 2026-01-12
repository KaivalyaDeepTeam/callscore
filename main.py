#!/usr/bin/env python3
"""
CallScore - Open Source Sales Call Scoring & Quality Audit

Usage:
    python main.py --download-models           # Download models (one-time)
    python main.py --list-models               # Check model status
    python main.py --file call.wav             # Process audio file
    python main.py --dir ./calls/              # Process directory
    python main.py --record                    # Record from microphone
    python main.py --device mps                # Use specific device (mps/cuda/cpu)
"""
import argparse
import sys
import json
import warnings
from pathlib import Path
from typing import List

# Suppress harmless warnings
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", message=".*attention mask.*pad token.*")

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Load environment variables from .env file
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.model_downloader import ModelDownloader
from src.models.device_manager import DeviceManager
from src.transcription.dual_transcriber import DualTranscriber, DualTranscriptResult
from src.transcription.whisper_large_v3 import TranscriptionResult
from src.merging.openai_merger import OpenAIMerger
from src.recording.mic_recorder import MicRecorder, RecordingConfig
from src.audio_processing.audio_loader import AudioLoader
from src.audio_processing.audio_levelling import AudioLevelling
from src.audio_processing.spectral_subtraction import SpectralSubtraction
from src.utils.logger import setup_logger, log_success, log_error, log_section
from src.utils.config import Config
from src.utils.helpers import get_audio_files, format_duration, validate_audio_file
from src.audit.sales_auditor import SalesAuditor, AuditResult

console = Console()


def print_banner():
    """Print application banner."""
    banner = """
[bold cyan]CallScore[/bold cyan]
[dim]Open Source Sales Call Scoring & Quality Audit[/dim]
    """
    console.print(Panel(banner, border_style="cyan"))


def handle_download_models(args):
    """Handle model download command."""
    downloader = ModelDownloader()

    if args.model:
        downloader.download(args.model, force=args.force)
    else:
        downloader.download_all(force=args.force)


def handle_list_models(args):
    """Handle list models command."""
    downloader = ModelDownloader()
    downloader.list_models()


def handle_list_devices(args):
    """Handle list devices command."""
    console.print("\n[bold cyan]Available Compute Devices[/bold cyan]")
    console.print("-" * 50)

    devices = DeviceManager.get_available_devices()
    for device in devices:
        console.print(f"  - {device}")

    console.print("-" * 50)

    # Show recommended
    dm = DeviceManager(preferred="auto")
    info = dm.get_device_info()
    console.print(f"\n[green]Recommended:[/green] {info.device_name}")

    # Also list audio devices
    console.print()
    recorder = MicRecorder()
    recorder.print_devices()


def check_models_downloaded() -> bool:
    """Check if required models are downloaded."""
    downloader = ModelDownloader()

    for model in ["whisper-large-v3", "whisper-hindi2hinglish"]:
        if not downloader.is_downloaded(model):
            log_error(f"Model not found: {model}")
            console.print(f"   Run: [cyan]python main.py --download-models[/cyan]")
            return False

    return True


def process_audio_file(
    audio_path: str,
    transcriber: DualTranscriber,
    merger: OpenAIMerger,
    output_dir: Path,
    preprocess: bool = True,
    romanize: bool = False,
    analyze: bool = False,
    audit: bool = False,
    audit_model: str = "o1"
) -> dict:
    """
    Process a single audio file.

    Audio preprocessing is enabled by default for maximum transcription accuracy.
    Preprocessing includes:
    - Voice Activity Detection (VAD)
    - Automatic Gain Control (AGC)
    - Noise reduction (Wiener filtering)
    - LUFS loudness normalization
    - De-clipping for distorted recordings

    Args:
        audio_path: Path to audio file
        transcriber: DualTranscriber instance
        merger: OpenAIMerger instance
        output_dir: Output directory
        preprocess: Apply audio preprocessing (default True for accuracy)
        romanize: Output Whisper V3 in Roman script instead of Devanagari
        analyze: Generate call analysis

    Returns:
        Result dictionary
    """
    audio_path = Path(audio_path)

    console.print(f"\n[bold]Processing: {audio_path.name}[/bold]")
    console.print("-" * 50)

    # Validate file
    is_valid, error = validate_audio_file(str(audio_path))
    if not is_valid:
        raise ValueError(error)

    # Prepare output paths
    output_stem = audio_path.stem.replace("_preprocessed", "")
    v3_txt_path = output_dir / f"{output_stem}_whisper_v3.txt"
    h2h_txt_path = output_dir / f"{output_stem}_hindi2hinglish.txt"

    # Callback to save transcripts immediately after each model completes
    def save_transcript_callback(model_name: str, result):
        """Save transcript immediately after model completes (before unloading)."""
        if model_name == "whisper_v3":
            with open(v3_txt_path, "w", encoding="utf-8") as f:
                f.write(result.text)
            console.print(f"\n[green]DONE[/green] Saved Whisper V3: {v3_txt_path}")
            console.print(f"  Preview: {result.text[:150]}...")
        elif model_name == "hindi2hinglish":
            with open(h2h_txt_path, "w", encoding="utf-8") as f:
                f.write(result.text)
            console.print(f"\n[green]DONE[/green] Saved Hindi2Hinglish: {h2h_txt_path}")
            console.print(f"  Preview: {result.text[:150]}...")

    # Dual transcription with integrated preprocessing (enabled by default)
    # Each transcript is saved immediately via callback before model is unloaded
    dual_result = transcriber.transcribe(
        str(audio_path),
        preprocess=preprocess,
        romanize=romanize,
        on_model_complete=save_transcript_callback
    )

    # Build base result
    result = {
        "audio_file": str(audio_path),
        "audio_duration": dual_result.whisper_v3.duration,
        "preprocessed_audio": dual_result.preprocessed_audio_path,
        "preprocessing_applied": dual_result.preprocessing_applied,
        "whisper_v3_transcript": dual_result.whisper_v3.text,
        "hindi2hinglish_transcript": dual_result.hindi2hinglish.text,
        "merged_transcript": None,
        "processing_time": dual_result.total_time
    }

    # Show preprocessed audio path
    if dual_result.preprocessed_audio_path:
        console.print(f"[dim]Preprocessed audio: {dual_result.preprocessed_audio_path}[/dim]")

    # Try to merge with OpenAI (may fail due to API issues)
    try:
        merged = merger.merge(dual_result)
        result["merged_transcript"] = merged.transcript

        # Save merged transcript
        txt_path = output_dir / f"{output_stem}_merged.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(merged.transcript)
        console.print(f"[green]DONE[/green] Saved: {txt_path}")

        # Analyze if requested
        if analyze:
            console.print("[dim]Analyzing call...[/dim]")
            analysis = merger.analyze_call(merged.transcript, merged.audio_duration)
            result["analysis"] = analysis.analysis

        # Audit if requested
        if audit:
            console.print(f"[dim]Running RAZT + Quality audit with {audit_model}...[/dim]")
            auditor = SalesAuditor(model=audit_model)
            audit_result = auditor.audit(
                transcript=merged.transcript,
                audio_file=audio_path.name,
                call_duration=merged.audio_duration,
                metadata=result.get("metadata")
            )
            result["audit"] = audit_result.to_dict()

            # Save audit JSON
            audit_path = output_dir / f"{output_stem}_audit.json"
            with open(audit_path, "w", encoding="utf-8") as f:
                f.write(audit_result.to_json(indent=2))
            console.print(f"[green]DONE[/green] Saved: {audit_path}")

            # Print summary
            print_audit_summary(audit_result)

    except Exception as e:
        console.print(f"\n[yellow]WARNING: OpenAI merge failed: {e}[/yellow]")
        console.print("[dim]Individual model transcripts were saved successfully.[/dim]")

    # Save JSON with all data
    json_path = output_dir / f"{output_stem}_transcript.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    console.print(f"[green]DONE[/green] Saved: {json_path}")

    return result


def handle_process_file(args):
    """Handle file processing command."""
    if not check_models_downloaded():
        sys.exit(1)

    # Initialize components
    console.print(f"\n[bold]Initializing on device: {args.device}[/bold]")

    transcriber = DualTranscriber(
        models_dir=args.models_dir,
        device=args.device
    )
    merge_model = getattr(args, 'merge_model', 'gpt-4o')
    thorough_merge = getattr(args, 'thorough_merge', False)
    merger = OpenAIMerger(model=merge_model, thorough=thorough_merge)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = process_audio_file(
            args.file,
            transcriber,
            merger,
            output_dir,
            preprocess=not getattr(args, 'no_preprocess', False),
            romanize=getattr(args, 'romanize', False),
            analyze=args.analyze,
            audit=getattr(args, 'audit', False),
            audit_model=getattr(args, 'audit_model', 'o1')
        )

        console.print("\n[bold green]Processing complete![/bold green]")
        console.print(f"Duration: {format_duration(result['audio_duration'])}")
        console.print(f"Processing time: {result['processing_time']:.1f}s")

    except Exception as e:
        log_error(f"Error processing file: {e}")
        raise
    finally:
        transcriber.unload_models()


def handle_process_directory(args):
    """Handle directory processing command."""
    if not check_models_downloaded():
        sys.exit(1)

    input_dir = Path(args.dir)
    if not input_dir.exists():
        log_error(f"Directory not found: {input_dir}")
        sys.exit(1)

    # Get audio files
    files = get_audio_files(str(input_dir), recursive=args.recursive)

    if not files:
        console.print(f"[yellow]No audio files found in {input_dir}[/yellow]")
        return

    console.print(f"\n[bold]Found {len(files)} audio file(s)[/bold]")

    # Initialize components
    transcriber = DualTranscriber(
        models_dir=args.models_dir,
        device=args.device
    )
    merge_model = getattr(args, 'merge_model', 'gpt-4o')
    thorough_merge = getattr(args, 'thorough_merge', False)
    merger = OpenAIMerger(model=merge_model, thorough=thorough_merge)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process files
    results = []
    errors = []

    for i, audio_file in enumerate(files):
        console.print(f"\n{'='*60}")
        console.print(f"[bold]File {i+1}/{len(files)}: {audio_file.name}[/bold]")
        console.print(f"{'='*60}")

        try:
            result = process_audio_file(
                str(audio_file),
                transcriber,
                merger,
                output_dir,
                preprocess=not getattr(args, 'no_preprocess', False),
                romanize=getattr(args, 'romanize', False),
                analyze=args.analyze,
                audit=getattr(args, 'audit', False),
                audit_model=getattr(args, 'audit_model', 'o1')
            )
            results.append(result)
        except Exception as e:
            log_error(f"Error processing {audio_file.name}: {e}")
            errors.append((audio_file.name, str(e)))

    # Cleanup
    transcriber.unload_models()

    # Summary
    console.print("\n" + "="*60)
    console.print("[bold]Processing Summary[/bold]")
    console.print("="*60)
    console.print(f"  Processed: {len(results)}/{len(files)}")
    console.print(f"  Errors: {len(errors)}")
    console.print(f"  Output: {output_dir}")

    if errors:
        console.print("\n[red]Errors:[/red]")
        for name, error in errors:
            console.print(f"  - {name}: {error}")


def handle_record(args):
    """Handle recording command."""
    if not check_models_downloaded():
        sys.exit(1)

    config = RecordingConfig(
        sample_rate=16000,
        channels=1
    )
    recorder = MicRecorder(config)

    # Test microphone
    if args.test_mic:
        recorder.test_microphone()
        return

    # Record
    console.print("\n[bold]Recording Mode[/bold]")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    recording_path = output_dir / f"recording_{timestamp}.wav"

    if args.duration:
        result = recorder.record_duration(args.duration, save_path=str(recording_path))
    else:
        console.print("Press Enter to stop recording...")
        result = recorder.record_until_stop(save_path=str(recording_path))

    console.print(f"\nRecorded: {format_duration(result.duration)}")

    # Process if requested
    if args.process:
        console.print("\n[bold]Processing recording...[/bold]")

        transcriber = DualTranscriber(
            models_dir=args.models_dir,
            device=args.device
        )
        merge_model = getattr(args, 'merge_model', 'gpt-4o')
        thorough_merge = getattr(args, 'thorough_merge', False)
        merger = OpenAIMerger(model=merge_model, thorough=thorough_merge)

        try:
            process_audio_file(
                str(recording_path),
                transcriber,
                merger,
                output_dir,
                preprocess=not getattr(args, 'no_preprocess', False),
                romanize=getattr(args, 'romanize', False),
                analyze=args.analyze,
                audit=getattr(args, 'audit', False),
                audit_model=getattr(args, 'audit_model', 'o1')
            )
        finally:
            transcriber.unload_models()


def handle_merge_only(args):
    """Handle merge-only command (merge existing transcripts)."""
    whisper_v3_path = Path(args.merge_only[0])
    hindi2hinglish_path = Path(args.merge_only[1])

    # Validate files exist
    if not whisper_v3_path.exists():
        console.print(f"[red]Error: Whisper V3 transcript not found: {whisper_v3_path}[/red]")
        sys.exit(1)
    if not hindi2hinglish_path.exists():
        console.print(f"[red]Error: Hindi2Hinglish transcript not found: {hindi2hinglish_path}[/red]")
        sys.exit(1)

    # Extract sample name and auto-load metadata
    # Sample name from whisper_v3 file: sample36_whisper_v3.txt -> sample36
    base_name = whisper_v3_path.stem.replace("_whisper_v3", "").replace("_v3", "")
    if not base_name:
        base_name = hindi2hinglish_path.stem.replace("_hindi2hinglish", "").replace("_h2h", "")

    # Auto-load metadata from metadata directory
    metadata = None
    metadata_dir = Path(getattr(args, 'metadata_dir', 'data/metadata'))
    metadata_path = metadata_dir / f"{base_name}.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        console.print(f"[dim]Loaded metadata: {metadata_path}[/dim]")
    else:
        console.print(f"[dim]No metadata found at: {metadata_path}[/dim]")

    console.print(f"\n[bold]Merging transcripts[/bold]")
    console.print("-" * 50)
    console.print(f"Sample: {base_name}")
    console.print(f"Whisper V3: {whisper_v3_path.name}")
    console.print(f"Hindi2Hinglish: {hindi2hinglish_path.name}")
    if metadata:
        if metadata.get('ownerEmail'):
            console.print(f"Counselor: {metadata['ownerEmail'].split('@')[0].replace('.', ' ').title()}")
        if metadata.get('callDurationFormatted'):
            console.print(f"Duration: {metadata['callDurationFormatted']}")
        if metadata.get('callType'):
            console.print(f"Call Type: {metadata['callType'].upper()}")

    # Read transcripts
    with open(whisper_v3_path, "r", encoding="utf-8") as f:
        whisper_v3_text = f.read()
    with open(hindi2hinglish_path, "r", encoding="utf-8") as f:
        hindi2hinglish_text = f.read()

    if not whisper_v3_text.strip() and not hindi2hinglish_text.strip():
        console.print("[red]Error: Both transcripts are empty[/red]")
        sys.exit(1)

    # Create mock DualTranscriptResult for the merger
    dual_result = DualTranscriptResult(
        whisper_v3=TranscriptionResult(
            text=whisper_v3_text,
            segments=[],
            language="hi",
            duration=0.0
        ),
        hindi2hinglish=TranscriptionResult(
            text=hindi2hinglish_text,
            segments=[],
            language="hi",
            duration=0.0
        ),
        audio_path="",
        total_time=0.0,
        preprocessing_applied=False
    )

    # Initialize merger with selected model
    merge_model = getattr(args, 'merge_model', 'gpt-4o')
    thorough_merge = getattr(args, 'thorough_merge', False)
    # GPT-5 models automatically enable thorough mode
    effective_thorough = thorough_merge or merge_model.startswith("gpt-5")
    console.print(f"[dim]Using model: {merge_model} (thorough: {effective_thorough})[/dim]")

    merger = OpenAIMerger(model=merge_model, thorough=thorough_merge)

    try:
        # Run merge with metadata if available
        merged = merger.merge(dual_result, metadata=metadata)

        # Save merged transcript (base_name already extracted earlier)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        merged_path = output_dir / f"{base_name}_merged.txt"
        with open(merged_path, "w", encoding="utf-8") as f:
            f.write(merged.transcript)

        console.print(f"\n[green]DONE[/green] Merged transcript saved: {merged_path}")

        # Optionally run audit if requested
        if getattr(args, 'audit', False):
            console.print(f"\n[dim]Running audit on merged transcript...[/dim]")
            audit_model = getattr(args, 'audit_model', 'o1')
            auditor = SalesAuditor(model=audit_model)

            result = auditor.audit(
                transcript=merged.transcript,
                audio_file=base_name,
                metadata=metadata  # Pass metadata for disposition verification
            )

            audit_path = output_dir / f"{base_name}_audit.json"
            with open(audit_path, "w", encoding="utf-8") as f:
                f.write(result.to_json(indent=2))

            console.print(f"[green]DONE[/green] Audit saved: {audit_path}")
            print_audit_summary(result)

    except Exception as e:
        console.print(f"[red]Merge failed: {e}[/red]")
        sys.exit(1)


def handle_audit_only(args):
    """Handle audit-only command (audit existing transcript)."""
    transcript_path = Path(args.audit_only)

    if not transcript_path.exists():
        console.print(f"[red]Error: Transcript not found: {transcript_path}[/red]")
        sys.exit(1)

    console.print(f"\n[bold]Auditing transcript: {transcript_path.name}[/bold]")
    console.print("-" * 50)

    # Extract sample name for metadata lookup
    # Handle patterns like: sample36_merged.txt -> sample36
    base_name = transcript_path.stem
    for suffix in ["_merged", "_transcript", "_whisper_v3", "_hindi2hinglish"]:
        base_name = base_name.replace(suffix, "")

    # Auto-load metadata from metadata directory
    metadata = None
    metadata_dir = Path(getattr(args, 'metadata_dir', 'data/metadata'))
    metadata_path = metadata_dir / f"{base_name}.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        console.print(f"[dim]Loaded metadata: {metadata_path}[/dim]")
        if metadata.get('disposition'):
            console.print(f"[dim]Disposition to verify: {metadata['disposition']}[/dim]")
    else:
        console.print(f"[dim]No metadata found at: {metadata_path}[/dim]")

    # Read transcript
    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = f.read()

    if not transcript.strip():
        console.print("[red]Error: Transcript is empty[/red]")
        sys.exit(1)

    # Initialize auditor with selected model
    audit_model = getattr(args, 'audit_model', 'o1')
    console.print(f"[dim]Using model: {audit_model}[/dim]")
    auditor = SalesAuditor(model=audit_model)

    # Run audit
    try:
        result = auditor.audit(
            transcript=transcript,
            audio_file=transcript_path.stem,
            metadata=metadata  # Pass metadata for disposition verification
        )

        # Save audit result
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        audit_path = output_dir / f"{transcript_path.stem}_audit.json"
        with open(audit_path, "w", encoding="utf-8") as f:
            f.write(result.to_json(indent=2))

        console.print(f"\n[green]DONE[/green] Audit saved: {audit_path}")

        # Print summary
        print_audit_summary(result)

    except Exception as e:
        console.print(f"[red]Audit failed: {e}[/red]")
        sys.exit(1)


def print_audit_summary(result: AuditResult):
    """Print a formatted audit summary."""
    console.print("\n" + "=" * 60)
    console.print("[bold cyan]AUDIT SUMMARY[/bold cyan]")
    console.print("=" * 60)

    # RAZT Section
    console.print("\n[bold]RAZT (Compliance Check)[/bold]")
    if result.razt.has_zt_violation:
        console.print(f"  [red]ALERT: ZERO TOLERANCE VIOLATION - TERMINATION REQUIRED[/red]")
        for v in result.razt.zt_violations:
            console.print(f"    • {v.violation_type}")
            console.print(f"      Evidence: \"{v.evidence[:100]}...\"")
    elif result.razt.has_ra_violation:
        console.print(f"  [yellow]WARNING: Red Alert Violation - Warning Required[/yellow]")
        for v in result.razt.ra_violations:
            console.print(f"    • {v.violation_type}")
    else:
        console.print(f"  [green]No compliance violations[/green]")

    # Quality Score Section
    console.print(f"\n[bold]Quality Scorecard[/bold]")
    console.print(f"  Score: {result.quality.total_score}/100 ({result.quality.grade})")
    console.print(f"  Markdowns: {result.quality.markdown_count}")

    # Top issues
    if result.quality.improvements:
        console.print(f"\n[bold]Areas for Improvement[/bold]")
        for imp in result.quality.improvements[:3]:
            console.print(f"  • {imp}")

    # Overall
    console.print(f"\n[bold]Recommendation: {result.overall_recommendation}[/bold]")
    console.print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="CallScore - Open Source Sales Call Scoring & Quality Audit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --download-models              # Download models (one-time)
  python main.py --list-models                  # Check model status
  python main.py --file call.wav                # Process audio file
  python main.py --dir ./calls/ --output ./out  # Process directory
  python main.py --record --process             # Record and process
  python main.py --file call.wav --device mps   # Use Mac GPU
  python main.py --file call.wav --device cuda  # Use NVIDIA GPU
        """
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--file", type=str, help="Audio file to process")
    input_group.add_argument("--dir", type=str, help="Directory of audio files")
    input_group.add_argument("--record", action="store_true", help="Record from microphone")

    # Device selection
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device: auto, cpu, cuda (NVIDIA GPU), mps (Mac GPU)"
    )

    # Output
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./data/output",
        help="Output directory"
    )

    # Model management
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download models and exit"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List model status"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available devices"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="./models",
        help="Models directory"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Specific model to download"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download models"
    )

    # Processing options
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        dest="no_preprocess",
        help="Disable audio preprocessing (preprocessing is ON by default for accuracy)"
    )
    parser.add_argument(
        "--romanize",
        action="store_true",
        help="Output Whisper V3 transcript in Roman script instead of Devanagari (Hinglish style)"
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Generate call analysis"
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Generate RAZT + Quality Scorecard audit (requires merged transcript)"
    )
    parser.add_argument(
        "--audit-only",
        type=str,
        metavar="TRANSCRIPT",
        help="Audit an existing transcript file (skip transcription)"
    )
    parser.add_argument(
        "--audit-model",
        type=str,
        default="o1",
        choices=["o1", "gpt-5.2", "gpt-5.2-thinking", "gpt-4o-2024-11-20", "gpt-4o"],
        help="OpenAI model for audit scoring (default: o1, use gpt-5.2 for latest model)"
    )
    parser.add_argument(
        "--merge-model",
        type=str,
        default="gpt-4o-2024-11-20",
        choices=["gpt-5.2", "gpt-5.2-thinking", "gpt-4o", "gpt-4o-2024-11-20", "o1", "o1-mini"],
        help="OpenAI model for transcript merging (default: gpt-4o-2024-11-20). Use o1 for best accuracy."
    )
    parser.add_argument(
        "--thorough-merge",
        action="store_true",
        default=True,
        help="Use thorough merging mode (ensures zero information loss) - enabled by default"
    )
    parser.add_argument(
        "--merge-only",
        type=str,
        nargs=2,
        metavar=("WHISPER_V3", "HINDI2HINGLISH"),
        help="Merge two existing transcripts (provide paths to whisper_v3 and hindi2hinglish transcript files)"
    )
    parser.add_argument(
        "--metadata-dir",
        type=str,
        default="data/metadata",
        metavar="DIR",
        help="Directory containing metadata JSON files (default: data/metadata). Files should be named {sample_name}.json"
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Process directories recursively"
    )

    # Recording options
    parser.add_argument(
        "--duration",
        type=float,
        help="Recording duration in seconds"
    )
    parser.add_argument(
        "--process",
        action="store_true",
        help="Process recording after capture"
    )
    parser.add_argument(
        "--test-mic",
        action="store_true",
        help="Test microphone and exit"
    )

    # Logging
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logger(level=log_level)

    # Print banner
    print_banner()

    # Handle commands
    if args.download_models:
        handle_download_models(args)
        return

    if args.list_models:
        handle_list_models(args)
        return

    if args.list_devices:
        handle_list_devices(args)
        return

    if args.file:
        handle_process_file(args)
        return

    if args.dir:
        handle_process_directory(args)
        return

    if args.record:
        handle_record(args)
        return

    if args.merge_only:
        handle_merge_only(args)
        return

    if args.audit_only:
        handle_audit_only(args)
        return

    # No command specified
    parser.print_help()


if __name__ == "__main__":
    main()