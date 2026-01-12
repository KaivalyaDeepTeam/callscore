"""
Configuration management for CallScore.
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import yaml
from dotenv import load_dotenv


@dataclass
class DeviceConfig:
    """Device configuration."""
    preferred: str = "auto"


@dataclass
class ModelConfig:
    """Model paths configuration."""
    dir: str = "./models"
    whisper_large_v3: str = "./models/whisper-large-v3"
    whisper_hindi2hinglish: str = "./models/whisper-hindi2hinglish"


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    sample_rate: int = 16000
    channels: int = 1
    chunk_duration: int = 30
    normalize: bool = True
    noise_reduction: bool = True


@dataclass
class TranscriptionConfig:
    """Transcription settings."""
    language: str = "hi"
    task: str = "transcribe"
    num_beams: int = 5
    max_new_tokens: int = 448


@dataclass
class OpenAIConfig:
    """OpenAI API configuration."""
    model: str = "gpt-4o"
    temperature: float = 0.3
    max_tokens: int = 4000
    api_key: Optional[str] = None


@dataclass
class RecordingConfig:
    """Recording configuration."""
    sample_rate: int = 16000
    channels: int = 1
    format: str = "wav"


@dataclass
class PathConfig:
    """Path configuration."""
    input: str = "./data/input"
    output: str = "./data/output"


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Optional[str] = None


@dataclass
class Config:
    """
    Main configuration class for CallScore.

    Loads configuration from config.yaml and environment variables.
    """
    device: DeviceConfig = field(default_factory=DeviceConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def load(cls, config_path: str = "config.yaml") -> "Config":
        """
        Load configuration from YAML file and environment.

        Args:
            config_path: Path to config.yaml

        Returns:
            Loaded Config instance
        """
        # Load environment variables from .env
        load_dotenv()

        config = cls()

        # Load from YAML if exists
        yaml_path = Path(config_path)
        if yaml_path.exists():
            with open(yaml_path, "r") as f:
                yaml_config = yaml.safe_load(f) or {}

            # Parse device config
            if "device" in yaml_config:
                config.device = DeviceConfig(**yaml_config["device"])

            # Parse models config
            if "models" in yaml_config:
                config.models = ModelConfig(**yaml_config["models"])

            # Parse audio config
            if "audio" in yaml_config:
                config.audio = AudioConfig(**yaml_config["audio"])

            # Parse transcription config
            if "transcription" in yaml_config:
                config.transcription = TranscriptionConfig(**yaml_config["transcription"])

            # Parse OpenAI config
            if "openai" in yaml_config:
                config.openai = OpenAIConfig(**yaml_config["openai"])

            # Parse recording config
            if "recording" in yaml_config:
                config.recording = RecordingConfig(**yaml_config["recording"])

            # Parse paths config
            if "paths" in yaml_config:
                config.paths = PathConfig(**yaml_config["paths"])

            # Parse logging config
            if "logging" in yaml_config:
                config.logging = LoggingConfig(**yaml_config["logging"])

        # Override with environment variables
        config._load_env_overrides()

        return config

    def _load_env_overrides(self):
        """Load configuration overrides from environment variables."""
        # OpenAI API key
        if api_key := os.getenv("OPENAI_API_KEY"):
            self.openai.api_key = api_key

        # Device preference
        if device := os.getenv("DEVICE"):
            self.device.preferred = device

        # Log level
        if log_level := os.getenv("LOG_LEVEL"):
            self.logging.level = log_level

    def validate(self) -> bool:
        """
        Validate configuration.

        Returns:
            True if valid, raises ValueError otherwise
        """
        # Check OpenAI API key
        if not self.openai.api_key:
            raise ValueError(
                "OpenAI API key not set. "
                "Set OPENAI_API_KEY environment variable or add to .env file."
            )

        # Check device preference
        valid_devices = ["auto", "cpu", "cuda", "mps"]
        if self.device.preferred not in valid_devices:
            raise ValueError(f"Invalid device: {self.device.preferred}. Must be one of {valid_devices}")

        return True

    def get_model_path(self, model_name: str) -> Path:
        """
        Get the full path to a model.

        Args:
            model_name: "whisper-large-v3" or "whisper-hindi2hinglish"

        Returns:
            Path to model directory
        """
        if model_name == "whisper-large-v3":
            return Path(self.models.whisper_large_v3)
        elif model_name == "whisper-hindi2hinglish":
            return Path(self.models.whisper_hindi2hinglish)
        else:
            return Path(self.models.dir) / model_name

    def ensure_directories(self):
        """Create necessary directories if they don't exist."""
        Path(self.paths.input).mkdir(parents=True, exist_ok=True)
        Path(self.paths.output).mkdir(parents=True, exist_ok=True)
        Path(self.models.dir).mkdir(parents=True, exist_ok=True)

        if self.logging.file:
            Path(self.logging.file).parent.mkdir(parents=True, exist_ok=True)
