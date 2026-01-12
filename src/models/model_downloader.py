"""
Download Whisper models locally for permanent storage.
Models are downloaded ONCE and always loaded from local disk.
"""
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from huggingface_hub import snapshot_download, HfApi
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn

from ..utils.logger import get_logger, console, log_success, log_error, log_warning


class ModelDownloader:
    """
    Downloads and manages Whisper models locally.

    Models are stored permanently in ./models/ directory.
    Once downloaded, they are always loaded from local disk.
    """

    MODELS: Dict[str, dict] = {
        "whisper-large-v3": {
            "repo_id": "openai/whisper-large-v3",
            "description": "OpenAI Whisper Large V3 - High accuracy multilingual STT",
            "size_gb": 3.0,
            "required_files": [
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocab.json",
                "merges.txt",
            ],
            "model_files": [
                "model.safetensors",
                "pytorch_model.bin",
            ]
        },
        "whisper-hindi2hinglish": {
            "repo_id": "Oriserve/Whisper-Hindi2Hinglish-Prime",
            "description": "Specialized Hindi/Hinglish transcription model",
            "size_gb": 1.5,
            "required_files": [
                "config.json",
                "preprocessor_config.json",
            ],
            "model_files": [
                "model.safetensors",
                "pytorch_model.bin",
            ]
        }
    }

    def __init__(self, models_dir: str = "./models"):
        """
        Initialize ModelDownloader.

        Args:
            models_dir: Directory to store downloaded models
        """
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(self.__class__.__name__)

        # Disable HF symlinks - we want actual files
        os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

    def get_model_path(self, model_name: str) -> Path:
        """
        Get local path for a model.

        Args:
            model_name: Name of the model

        Returns:
            Path to model directory
        """
        return self.models_dir / model_name

    def is_downloaded(self, model_name: str) -> bool:
        """
        Check if model is already downloaded and valid.

        Args:
            model_name: Name of the model

        Returns:
            True if model is downloaded and has required files
        """
        if model_name not in self.MODELS:
            return False

        model_path = self.get_model_path(model_name)
        model_info = self.MODELS[model_name]

        if not model_path.exists():
            return False

        # Check required config files
        for required_file in model_info["required_files"]:
            if not (model_path / required_file).exists():
                self.logger.debug(f"Missing required file: {required_file}")
                return False

        # Check for at least one model file (including sharded models)
        has_model = any(
            (model_path / f).exists()
            for f in model_info["model_files"]
        )

        # Also check for sharded safetensors (e.g., model-00001-of-00002.safetensors)
        if not has_model:
            sharded_files = list(model_path.glob("model-*.safetensors"))
            has_model = len(sharded_files) > 0

        # Also check for index file (indicates sharded model)
        if not has_model:
            has_model = (model_path / "model.safetensors.index.json").exists()

        if not has_model:
            self.logger.debug("No model file found")
            return False

        return True

    def download(self, model_name: str, force: bool = False) -> Path:
        """
        Download a model to local storage.

        Args:
            model_name: "whisper-large-v3" or "whisper-hindi2hinglish"
            force: Force re-download even if exists

        Returns:
            Path to downloaded model
        """
        if model_name not in self.MODELS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available models: {list(self.MODELS.keys())}"
            )

        model_info = self.MODELS[model_name]
        model_path = self.get_model_path(model_name)

        # Check if already downloaded
        if self.is_downloaded(model_name) and not force:
            log_success(f"Model already downloaded: {model_path}")
            return model_path

        # Remove existing directory if force download
        if force and model_path.exists():
            self.logger.info(f"Force download: removing existing {model_path}")
            shutil.rmtree(model_path)

        console.print(f"\n[bold blue]Downloading: {model_info['repo_id']}[/bold blue]")
        console.print(f"  Description: {model_info['description']}")
        console.print(f"  Estimated size: ~{model_info['size_gb']} GB")
        console.print(f"  Destination: {model_path}")
        console.print(f"  [dim]This is a one-time download...[/dim]\n")

        try:
            # Download using snapshot_download
            snapshot_download(
                repo_id=model_info["repo_id"],
                local_dir=str(model_path),
                local_dir_use_symlinks=False,  # IMPORTANT: Store actual files
                resume_download=True
            )

            # Verify download
            if not self.is_downloaded(model_name):
                raise RuntimeError(f"Download verification failed for {model_name}")

            log_success(f"Download complete: {model_path}")
            self._print_model_size(model_path)

            return model_path

        except Exception as e:
            log_error(f"Failed to download {model_name}: {e}")
            raise

    def download_all(self, force: bool = False):
        """
        Download all required models.

        Args:
            force: Force re-download even if exists
        """
        console.print("\n" + "=" * 60)
        console.print("[bold cyan]DOWNLOADING ALL WHISPER MODELS[/bold cyan]")
        console.print("=" * 60)
        console.print(f"Storage location: {self.models_dir}")
        console.print("Models will be stored permanently for offline use.\n")

        success_count = 0
        failed = []

        for model_name in self.MODELS:
            try:
                self.download(model_name, force)
                success_count += 1
            except Exception as e:
                failed.append((model_name, str(e)))
                log_error(f"Failed to download {model_name}: {e}")

        console.print("\n" + "=" * 60)

        if failed:
            console.print(f"[red]Downloaded {success_count}/{len(self.MODELS)} models[/red]")
            for name, error in failed:
                console.print(f"  [red]Failed: {name} - {error}[/red]")
        else:
            console.print(f"[green]Successfully downloaded all {len(self.MODELS)} models[/green]")

        self.list_models()

    def list_models(self):
        """List all models and their status."""
        console.print("\n[bold cyan]MODEL STATUS[/bold cyan]")
        console.print("-" * 50)

        total_size = 0

        for name, info in self.MODELS.items():
            path = self.get_model_path(name)
            downloaded = self.is_downloaded(name)

            if downloaded:
                # Calculate actual size
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                size_gb = size / 1e9
                total_size += size
                console.print(f"  [green]DOWNLOADED[/green]: {name} ({size_gb:.2f} GB)")
            else:
                console.print(f"  [red]NOT DOWNLOADED[/red]: {name} (~{info['size_gb']} GB)")

        console.print("-" * 50)
        console.print(f"  Total size: {total_size / 1e9:.2f} GB")
        console.print(f"  Location: {self.models_dir}")
        console.print()

    def _print_model_size(self, model_path: Path):
        """Print the size of a downloaded model."""
        size = sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file())
        console.print(f"  Actual size: {size / 1e9:.2f} GB")

    def get_model_info(self, model_name: str) -> Optional[dict]:
        """
        Get information about a model.

        Args:
            model_name: Name of the model

        Returns:
            Model info dictionary or None
        """
        return self.MODELS.get(model_name)

    def verify_model(self, model_name: str) -> bool:
        """
        Verify model integrity.

        Args:
            model_name: Name of the model

        Returns:
            True if model is valid
        """
        if not self.is_downloaded(model_name):
            return False

        model_path = self.get_model_path(model_name)

        # Try to load config.json
        config_path = model_path / "config.json"
        try:
            import json
            with open(config_path) as f:
                json.load(f)
            return True
        except Exception as e:
            self.logger.error(f"Model verification failed: {e}")
            return False

    def delete_model(self, model_name: str) -> bool:
        """
        Delete a downloaded model.

        Args:
            model_name: Name of the model

        Returns:
            True if deleted successfully
        """
        model_path = self.get_model_path(model_name)

        if not model_path.exists():
            log_warning(f"Model not found: {model_name}")
            return False

        try:
            shutil.rmtree(model_path)
            log_success(f"Deleted model: {model_name}")
            return True
        except Exception as e:
            log_error(f"Failed to delete {model_name}: {e}")
            return False

    def get_disk_usage(self) -> dict:
        """
        Get disk usage statistics.

        Returns:
            Dictionary with usage stats
        """
        total_size = 0
        model_sizes = {}

        for name in self.MODELS:
            path = self.get_model_path(name)
            if path.exists():
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                model_sizes[name] = size
                total_size += size
            else:
                model_sizes[name] = 0

        return {
            "total_bytes": total_size,
            "total_gb": total_size / 1e9,
            "models": model_sizes
        }
