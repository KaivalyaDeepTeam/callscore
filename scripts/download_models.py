#!/usr/bin/env python3
"""
Download all required Whisper models.

This script downloads models once to local storage.
After download, no internet connection is required.

Usage:
    python scripts/download_models.py              # Download all models
    python scripts/download_models.py --list       # List model status
    python scripts/download_models.py --force      # Force re-download
    python scripts/download_models.py --model whisper-large-v3  # Specific model
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.model_downloader import ModelDownloader


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Download Whisper models for CallScore"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if models exist"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List models and their status"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["whisper-large-v3", "whisper-hindi2hinglish"],
        help="Download specific model only"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="./models",
        help="Directory to store models"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify model integrity"
    )

    args = parser.parse_args()

    # Initialize downloader
    downloader = ModelDownloader(models_dir=args.models_dir)

    if args.list:
        downloader.list_models()
        return

    if args.verify:
        print("\nVerifying models...")
        for model_name in downloader.MODELS:
            if downloader.is_downloaded(model_name):
                valid = downloader.verify_model(model_name)
                status = "Valid" if valid else "Invalid"
                print(f"  {model_name}: {status}")
            else:
                print(f"  {model_name}: Not downloaded")
        return

    if args.model:
        downloader.download(args.model, force=args.force)
    else:
        downloader.download_all(force=args.force)

    print("\nModels ready for offline use!")
    print(f"   Location: {downloader.models_dir}")


if __name__ == "__main__":
    main()
