#!/usr/bin/env python3
"""
Test PyTorch inference with downloaded models.

This script verifies that models can be loaded and run inference.

Usage:
    python scripts/test_inference.py                    # Run all tests
    python scripts/test_inference.py --device mps       # Test on Mac GPU
    python scripts/test_inference.py --device cuda      # Test on NVIDIA GPU
    python scripts/test_inference.py --audio test.wav   # Test with specific audio
"""
import sys
import time
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rich.console import Console
from rich.table import Table

console = Console()


def test_device_manager(device: str = "auto"):
    """Test device detection and selection."""
    console.print("\n[bold cyan]Testing Device Manager[/bold cyan]")
    console.print("-" * 50)

    from src.models.device_manager import DeviceManager

    dm = DeviceManager(preferred=device)
    dm.print_info()

    # Get available devices
    available = DeviceManager.get_available_devices()
    console.print(f"\nAvailable devices: {available}")

    return dm


def test_model_loading(device_manager, model_name: str):
    """Test loading a model."""
    console.print(f"\n[bold cyan]Testing Model: {model_name}[/bold cyan]")
    console.print("-" * 50)

    from src.models.model_downloader import ModelDownloader

    downloader = ModelDownloader()

    if not downloader.is_downloaded(model_name):
        console.print(f"[red]Model not downloaded: {model_name}[/red]")
        return False

    model_path = downloader.get_model_path(model_name)
    console.print(f"Model path: {model_path}")

    start_time = time.time()

    try:
        if model_name == "whisper-large-v3":
            from src.transcription.whisper_large_v3 import WhisperLargeV3
            model = WhisperLargeV3(
                model_path=str(model_path),
                device_manager=device_manager
            )
        else:
            from src.transcription.whisper_hindi2hinglish import WhisperHindi2Hinglish
            model = WhisperHindi2Hinglish(
                model_path=str(model_path),
                device_manager=device_manager
            )

        load_time = time.time() - start_time
        console.print(f"[green]DONE[/green] Model loaded in {load_time:.2f}s")

        # Check memory usage
        mem = device_manager.get_memory_usage()
        if mem:
            console.print(f"GPU Memory: {mem['allocated']:.2f} GB allocated")

        # Unload
        model.unload()
        console.print("[green]DONE[/green] Model unloaded")

        return True

    except Exception as e:
        console.print(f"[red]FAILED[/red] Failed to load model: {e}")
        return False


def test_inference(device_manager, audio_path: str = None):
    """Test inference with audio."""
    console.print("\n[bold cyan]Testing Inference[/bold cyan]")
    console.print("-" * 50)

    # Generate test audio if none provided
    if audio_path is None:
        console.print("Generating synthetic test audio...")
        # Create 3 seconds of synthetic audio (sine wave)
        duration = 3.0
        sample_rate = 16000
        t = np.linspace(0, duration, int(duration * sample_rate), dtype=np.float32)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone

        # Save temporarily
        import soundfile as sf
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sample_rate)
            audio_path = f.name
        console.print(f"Test audio: {audio_path}")
    else:
        console.print(f"Test audio: {audio_path}")

    # Test Whisper V3
    console.print("\n[dim]Testing Whisper Large V3 inference...[/dim]")
    try:
        from src.transcription.whisper_large_v3 import WhisperLargeV3

        model = WhisperLargeV3(
            model_path="./models/whisper-large-v3",
            device_manager=device_manager
        )

        start_time = time.time()
        result = model.transcribe(audio_path, language="hi")
        inference_time = time.time() - start_time

        console.print(f"[green]DONE[/green] Whisper V3 inference: {inference_time:.2f}s")
        console.print(f"   Output: {result.text[:100] if result.text else '(silence detected)'}")

        model.unload()

    except Exception as e:
        console.print(f"[red]FAILED[/red] Whisper V3 inference failed: {e}")

    # Test Hindi2Hinglish
    console.print("\n[dim]Testing Hindi2Hinglish inference...[/dim]")
    try:
        from src.transcription.whisper_hindi2hinglish import WhisperHindi2Hinglish

        model = WhisperHindi2Hinglish(
            model_path="./models/whisper-hindi2hinglish",
            device_manager=device_manager
        )

        start_time = time.time()
        result = model.transcribe(audio_path)
        inference_time = time.time() - start_time

        console.print(f"[green]DONE[/green] Hindi2Hinglish inference: {inference_time:.2f}s")
        console.print(f"   Output: {result.text[:100] if result.text else '(silence detected)'}")

        model.unload()

    except Exception as e:
        console.print(f"[red]FAILED[/red] Hindi2Hinglish inference failed: {e}")


def test_dual_transcriber(device_manager, audio_path: str = None):
    """Test dual transcriber."""
    console.print("\n[bold cyan]Testing Dual Transcriber[/bold cyan]")
    console.print("-" * 50)

    if audio_path is None:
        console.print("[yellow]Skipping (no audio file provided)[/yellow]")
        return

    from src.transcription.dual_transcriber import DualTranscriber

    try:
        transcriber = DualTranscriber(device=device_manager.preferred.value)

        start_time = time.time()
        result = transcriber.transcribe(audio_path)
        total_time = time.time() - start_time

        console.print(f"[green]DONE[/green] Dual transcription complete: {total_time:.2f}s")
        console.print(f"   Whisper V3: {result.whisper_v3.text[:80]}...")
        console.print(f"   Hindi2Hinglish: {result.hindi2hinglish.text[:80]}...")

        transcriber.unload_models()

    except Exception as e:
        console.print(f"[red]FAILED[/red] Dual transcriber failed: {e}")


def print_summary(results: dict):
    """Print test summary."""
    console.print("\n" + "=" * 60)
    console.print("[bold cyan]Test Summary[/bold cyan]")
    console.print("=" * 60)

    table = Table()
    table.add_column("Test", style="cyan")
    table.add_column("Status", style="green")

    for test_name, passed in results.items():
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        table.add_row(test_name, status)

    console.print(table)

    all_passed = all(results.values())
    if all_passed:
        console.print("\n[bold green]All tests passed![/bold green]")
    else:
        console.print("\n[bold red]Some tests failed![/bold red]")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Test PyTorch inference with Whisper models"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to test on"
    )
    parser.add_argument(
        "--audio",
        type=str,
        help="Audio file to test with"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test (skip inference)"
    )

    args = parser.parse_args()

    console.print("\n[bold]CallScore - Inference Test[/bold]")
    console.print("=" * 60)

    results = {}

    # Test device manager
    try:
        dm = test_device_manager(args.device)
        results["Device Manager"] = True
    except Exception as e:
        console.print(f"[red]Device Manager test failed: {e}[/red]")
        results["Device Manager"] = False
        return

    # Test model loading
    for model in ["whisper-large-v3", "whisper-hindi2hinglish"]:
        results[f"Load {model}"] = test_model_loading(dm, model)

    # Test inference (unless quick mode)
    if not args.quick:
        try:
            test_inference(dm, args.audio)
            results["Inference"] = True
        except Exception as e:
            console.print(f"[red]Inference test failed: {e}[/red]")
            results["Inference"] = False

        if args.audio:
            try:
                test_dual_transcriber(dm, args.audio)
                results["Dual Transcriber"] = True
            except Exception as e:
                results["Dual Transcriber"] = False

    # Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
