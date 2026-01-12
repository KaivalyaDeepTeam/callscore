#!/usr/bin/env python3
"""
Download sample audio files with transcripts for testing CallScore.

Downloads samples from public domain sources:
- Open Speech Repository (English HARVARD sentences)
- LibriVox (Public domain audiobooks)

Also generates synthetic test audio for additional language testing.

Usage:
    python scripts/download_samples.py
    python scripts/download_samples.py --generate-synthetic  # Include synthetic samples
"""

import os
import sys
import json
import argparse
import urllib.request
import urllib.error
from pathlib import Path

# Base directories
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
SAMPLES_DIR = PROJECT_DIR / "samples"


# Sample definitions with source URLs and transcripts
SAMPLES = {
    "english": {
        "name": "English (US Female)",
        "filename": "english_sample.wav",
        "url": "https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0010_8k.wav",
        "source": "Open Speech Repository - HARVARD Sentences",
        "transcript": "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. It's easy to tell the depth of a well. These days a chicken leg is a rare dish. Rice is often served in round bowls. The juice of lemons makes fine punch. The box was thrown beside the parked truck. The hogs were fed chopped corn and garbage. Four hours of steady work faced us. A large size in stockings is hard to sell.",
        "duration_seconds": 30,
        "sample_rate": 8000,
        "language_code": "en",
    },
    "english_male": {
        "name": "English (US Male)",
        "filename": "english_male_sample.wav",
        "url": "https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0030_8k.wav",
        "source": "Open Speech Repository - HARVARD Sentences",
        "transcript": "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. It's easy to tell the depth of a well. These days a chicken leg is a rare dish. Rice is often served in round bowls. The juice of lemons makes fine punch. The box was thrown beside the parked truck. The hogs were fed chopped corn and garbage. Four hours of steady work faced us. A large size in stockings is hard to sell.",
        "duration_seconds": 30,
        "sample_rate": 8000,
        "language_code": "en",
    },
    "english_literature": {
        "name": "English (Literature)",
        "filename": "english_literature_sample.mp3",
        "url": "https://archive.org/download/war_and_peace_01_librivox/war_and_peace_01_01_tolstoy_64kb.mp3",
        "source": "LibriVox - War and Peace by Leo Tolstoy (English)",
        "transcript": "War and Peace. Book One: 1805. Part One. Chapter One. Well, Prince, so Genoa and Lucca are now just family estates of the Buonapartes. But I warn you, if you don't tell me that this means war, if you still try to defend the infamies and horrors perpetrated by that Antichrist, I really believe he is Antichrist, I will have nothing more to do with you and you are no longer my friend.",
        "duration_seconds": 60,
        "notes": "Opening of War and Peace - English translation",
        "language_code": "en",
    },
    "spanish": {
        "name": "Spanish",
        "filename": "spanish_sample.mp3",
        "url": "https://archive.org/download/donquijote_2507_librivox/donquijote_001_cervantes_64kb.mp3",
        "source": "LibriVox - Don Quijote by Miguel de Cervantes",
        "transcript": "El ingenioso hidalgo don Quijote de la Mancha. Primera parte. Capítulo primero. Que trata de la condición y ejercicio del famoso hidalgo Don Quijote de la Mancha. En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo corredor.",
        "duration_seconds": 120,
        "notes": "Opening of Don Quixote - Original Spanish",
        "language_code": "es",
    },
}


# Synthetic samples for languages where public domain downloads are unavailable
SYNTHETIC_SAMPLES = {
    "italian_synthetic": {
        "name": "Italian (Synthetic Test)",
        "filename": "italian_synthetic_sample.wav",
        "source": "Generated test audio",
        "transcript": "[Synthetic test tone - use for audio pipeline testing]",
        "duration_seconds": 5,
        "sample_rate": 16000,
        "notes": "Synthetic audio for testing Italian language detection. For real transcription testing, provide your own Italian audio file.",
        "language_code": "it",
        "synthetic": True,
    },
    "russian_synthetic": {
        "name": "Russian (Synthetic Test)",
        "filename": "russian_synthetic_sample.wav",
        "source": "Generated test audio",
        "transcript": "[Synthetic test tone - use for audio pipeline testing]",
        "duration_seconds": 5,
        "sample_rate": 16000,
        "notes": "Synthetic audio for testing Russian language detection. For real transcription testing, provide your own Russian audio file.",
        "language_code": "ru",
        "synthetic": True,
    },
    "arabic_synthetic": {
        "name": "Arabic (Synthetic Test)",
        "filename": "arabic_synthetic_sample.wav",
        "source": "Generated test audio",
        "transcript": "[Synthetic test tone - use for audio pipeline testing]",
        "duration_seconds": 5,
        "sample_rate": 16000,
        "notes": "Synthetic audio for testing Arabic language detection. For real transcription testing, provide your own Arabic audio file.",
        "language_code": "ar",
        "synthetic": True,
    },
    "hindi_synthetic": {
        "name": "Hindi (Synthetic Test)",
        "filename": "hindi_synthetic_sample.wav",
        "source": "Generated test audio",
        "transcript": "[Synthetic test tone - use for audio pipeline testing]",
        "duration_seconds": 5,
        "sample_rate": 16000,
        "notes": "Synthetic audio for testing Hindi language detection. For real transcription testing, provide your own Hindi audio file.",
        "language_code": "hi",
        "synthetic": True,
    },
}


def download_file(url: str, dest_path: Path, timeout: int = 60, retries: int = 3) -> bool:
    """Download a file from URL to destination path with retry logic."""
    import time

    print(f"  Downloading from: {url}")
    print(f"  Saving to: {dest_path}")

    for attempt in range(retries):
        try:
            # Create request with user agent
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                    "Accept": "*/*",
                }
            )

            with urllib.request.urlopen(request, timeout=timeout) as response:
                total_size = response.headers.get("Content-Length")
                if total_size:
                    total_size = int(total_size)
                    print(f"  File size: {total_size / 1024 / 1024:.2f} MB")

                # Download with progress
                data = response.read()

                with open(dest_path, "wb") as f:
                    f.write(data)

                print(f"  Downloaded: {len(data) / 1024:.1f} KB")
                return True

        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"  Server busy (503), retrying in {wait_time}s... (attempt {attempt + 1}/{retries})")
                time.sleep(wait_time)
                continue
            print(f"  ERROR: Failed to download - {e}")
            return False
        except urllib.error.URLError as e:
            print(f"  ERROR: Failed to download - {e}")
            return False
        except Exception as e:
            print(f"  ERROR: {e}")
            return False

    return False


def generate_synthetic_audio(dest_path: Path, duration_seconds: float, sample_rate: int) -> bool:
    """Generate a synthetic test audio file with multiple tones."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        print("  ERROR: numpy and soundfile required for synthetic audio generation")
        print("  Install with: pip install numpy soundfile")
        return False

    print(f"  Generating synthetic audio: {dest_path}")
    print(f"  Duration: {duration_seconds}s, Sample rate: {sample_rate}Hz")

    try:
        # Generate a sequence of tones to create a more interesting test signal
        t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds))

        # Create a chord progression (C major -> G major -> A minor -> F major)
        frequencies = [
            (261.63, 329.63, 392.00),  # C major
            (392.00, 493.88, 587.33),  # G major
            (440.00, 523.25, 659.25),  # A minor
            (349.23, 440.00, 523.25),  # F major
        ]

        audio = np.zeros_like(t)
        segment_length = len(t) // len(frequencies)

        for i, chord in enumerate(frequencies):
            start = i * segment_length
            end = start + segment_length if i < len(frequencies) - 1 else len(t)
            segment_t = t[start:end] - t[start]

            # Create chord
            segment = np.zeros_like(segment_t)
            for freq in chord:
                segment += 0.3 * np.sin(2 * np.pi * freq * segment_t)

            # Apply envelope (fade in/out)
            envelope_len = len(segment) // 10
            envelope = np.ones_like(segment)
            envelope[:envelope_len] = np.linspace(0, 1, envelope_len)
            envelope[-envelope_len:] = np.linspace(1, 0, envelope_len)

            audio[start:end] = segment * envelope

        # Normalize
        audio = audio / np.max(np.abs(audio)) * 0.8

        sf.write(str(dest_path), audio.astype(np.float32), sample_rate)
        print(f"  Generated: {dest_path.name}")
        return True

    except Exception as e:
        print(f"  ERROR: Failed to generate audio - {e}")
        return False


def create_transcript_file(sample_key: str, sample_info: dict, samples_dir: Path):
    """Create a transcript JSON file for a sample."""
    transcript_path = samples_dir / f"{sample_key}_transcript.json"

    transcript_data = {
        "name": sample_info["name"],
        "audio_file": sample_info["filename"],
        "source": sample_info["source"],
        "transcript": sample_info["transcript"],
        "duration_seconds": sample_info.get("duration_seconds"),
        "language_code": sample_info.get("language_code", "en"),
        "notes": sample_info.get("notes", ""),
    }

    if "transcript_romanized" in sample_info:
        transcript_data["transcript_romanized"] = sample_info["transcript_romanized"]

    if sample_info.get("synthetic"):
        transcript_data["synthetic"] = True

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(transcript_data, f, ensure_ascii=False, indent=2)

    print(f"  Created transcript: {transcript_path.name}")


def create_readme(samples_dir: Path, downloaded_samples: dict, synthetic_samples: dict):
    """Create README for samples directory."""
    readme_path = samples_dir / "README.md"

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# CallScore Sample Audio Files\n\n")
        f.write("Sample audio files for testing transcription functionality.\n\n")

        f.write("## Downloaded Samples\n\n")
        f.write("These are real speech samples from public domain sources:\n\n")
        f.write("| Language | File | Source | Duration |\n")
        f.write("|----------|------|--------|----------|\n")
        for sample_key, sample_info in downloaded_samples.items():
            f.write(f"| {sample_info['name']} | `{sample_info['filename']}` | {sample_info['source']} | ~{sample_info.get('duration_seconds', 60)}s |\n")

        if synthetic_samples:
            f.write("\n## Synthetic Test Samples\n\n")
            f.write("These are generated test tones for audio pipeline testing:\n\n")
            f.write("| Language | File | Notes |\n")
            f.write("|----------|------|-------|\n")
            for sample_key, sample_info in synthetic_samples.items():
                f.write(f"| {sample_info['name']} | `{sample_info['filename']}` | {sample_info.get('notes', '')} |\n")

        f.write("\n## Testing Transcription\n\n")
        f.write("```bash\n")
        f.write("# Test English samples\n")
        f.write("python main.py --file samples/english_sample.wav --language en --device mps\n")
        f.write("python main.py --file samples/english_male_sample.wav --language en --device mps\n")
        f.write("python main.py --file samples/english_literature_sample.mp3 --language en --device mps\n\n")
        f.write("# Test Spanish sample\n")
        f.write("python main.py --file samples/spanish_sample.mp3 --language es --device mps\n")
        f.write("```\n\n")

        f.write("## Adding Your Own Samples\n\n")
        f.write("To test other languages (Italian, Russian, Arabic, Hindi), add your own audio files:\n\n")
        f.write("1. Place audio file in `samples/` directory\n")
        f.write("2. Create a transcript JSON file with the same base name\n")
        f.write("3. Run transcription with appropriate language code\n\n")
        f.write("Example transcript file (`my_sample_transcript.json`):\n")
        f.write("```json\n")
        f.write('{\n')
        f.write('  "name": "My Sample",\n')
        f.write('  "audio_file": "my_sample.wav",\n')
        f.write('  "source": "My source",\n')
        f.write('  "transcript": "Expected transcription text",\n')
        f.write('  "language_code": "it"\n')
        f.write('}\n')
        f.write("```\n\n")

        f.write("## Supported Languages\n\n")
        f.write("CallScore supports these language codes:\n")
        f.write("- `en` - English\n")
        f.write("- `es` - Spanish\n")
        f.write("- `it` - Italian\n")
        f.write("- `ru` - Russian\n")
        f.write("- `ar` - Arabic\n")
        f.write("- `hi` - Hindi\n\n")

        f.write("## License\n\n")
        f.write("Downloaded samples are from public domain sources (Open Speech Repository, LibriVox).\n")


def main():
    """Download all sample files."""
    parser = argparse.ArgumentParser(description="Download sample audio files for CallScore testing")
    parser.add_argument("--generate-synthetic", action="store_true",
                       help="Generate synthetic test audio for additional languages")
    args = parser.parse_args()

    print("=" * 60)
    print("CallScore Sample Audio Downloader")
    print("=" * 60)
    print()

    # Create samples directory
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Samples directory: {SAMPLES_DIR}")
    print()

    # Track results
    success_count = 0
    failed = []
    downloaded_samples = {}
    generated_samples = {}

    # Download real samples
    for sample_key, sample_info in SAMPLES.items():
        print(f"\n[{sample_info['name']}]")
        print("-" * 40)

        dest_path = SAMPLES_DIR / sample_info["filename"]

        # Skip if already exists
        if dest_path.exists():
            print(f"  Already exists: {sample_info['filename']}")
            create_transcript_file(sample_key, sample_info, SAMPLES_DIR)
            downloaded_samples[sample_key] = sample_info
            success_count += 1
            continue

        # Download
        if download_file(sample_info["url"], dest_path):
            create_transcript_file(sample_key, sample_info, SAMPLES_DIR)
            downloaded_samples[sample_key] = sample_info
            success_count += 1
        else:
            failed.append(sample_info["name"])

    # Generate synthetic samples if requested
    if args.generate_synthetic:
        print("\n" + "=" * 60)
        print("Generating Synthetic Test Samples")
        print("=" * 60)

        for sample_key, sample_info in SYNTHETIC_SAMPLES.items():
            print(f"\n[{sample_info['name']}]")
            print("-" * 40)

            dest_path = SAMPLES_DIR / sample_info["filename"]

            if dest_path.exists():
                print(f"  Already exists: {sample_info['filename']}")
                create_transcript_file(sample_key, sample_info, SAMPLES_DIR)
                generated_samples[sample_key] = sample_info
                continue

            if generate_synthetic_audio(
                dest_path,
                sample_info["duration_seconds"],
                sample_info["sample_rate"]
            ):
                create_transcript_file(sample_key, sample_info, SAMPLES_DIR)
                generated_samples[sample_key] = sample_info

    # Create README
    create_readme(SAMPLES_DIR, downloaded_samples, generated_samples)

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Downloaded: {success_count}/{len(SAMPLES)}")
    if args.generate_synthetic:
        print(f"  Synthetic: {len(generated_samples)}/{len(SYNTHETIC_SAMPLES)}")
    if failed:
        print(f"  Failed: {', '.join(failed)}")
    print(f"\nSamples saved to: {SAMPLES_DIR}")
    print("\nTest with:")
    print("  python main.py --file samples/english_sample.wav --device mps")

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
