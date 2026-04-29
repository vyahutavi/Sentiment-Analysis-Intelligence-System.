"""
Configuration loader for the Sentiment Analysis Pipeline.

Reads config.yaml and provides typed access to all settings.
CLI arguments override YAML values.
"""

import os
import yaml
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Default config path relative to project root
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")


@dataclass
class PathsConfig:
    raw_data: str = "data/raw/reviews.csv"
    processed_data: str = "data/processed/processed_reviews.csv"
    output: str = "data/output/results.csv"
    report: str = "data/output/dashboard.html"
    evaluation: str = "data/output/evaluation_report.txt"
    model_dir: str = "models/sentiment_roberta"


@dataclass
class PreprocessingConfig:
    spacy_model: str = "en_core_web_sm"
    batch_size: int = 256
    language_filter: bool = True
    min_word_count: int = 2


@dataclass
class InferenceConfig:
    model: str = "cardiffnlp/twitter-roberta-base-sentiment"
    batch_size: int = 32
    max_length: int = 128
    min_confidence: float = 0.0
    mixed_sentiment_gap: float = 0.10
    output_format: str = "csv"


@dataclass
class TrainingConfig:
    base_model: str = "roberta-base"
    num_labels: int = 3
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    test_split: float = 0.2
    warmup_ratio: float = 0.1
    metric: str = "f1"
    seed: int = 42


@dataclass
class ReportConfig:
    generate: bool = True
    title: str = "Sentiment Analysis Report"
    top_n_reviews: int = 5


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    report: ReportConfig = field(default_factory=ReportConfig)


def _merge_dict(target: object, source: dict):
    """Recursively merge a dict into a dataclass instance."""
    if source is None:
        return
    for key, value in source.items():
        if hasattr(target, key):
            setattr(target, key, value)


def load_config(config_path: Optional[str] = None, cli_overrides: Optional[dict] = None) -> PipelineConfig:
    """
    Load pipeline configuration.

    Priority: CLI overrides > YAML file > dataclass defaults.

    Args:
        config_path: Path to YAML config file. Uses default if None.
        cli_overrides: Dict of CLI overrides (flat keys like 'batch_size').

    Returns:
        Fully populated PipelineConfig.
    """
    config = PipelineConfig()

    # --- Load YAML if it exists ---
    path = config_path or DEFAULT_CONFIG_PATH
    if os.path.exists(path):
        logger.info(f"Loading config from {path}")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        _merge_dict(config.paths, raw.get("paths"))
        _merge_dict(config.preprocessing, raw.get("preprocessing"))
        _merge_dict(config.inference, raw.get("inference"))
        _merge_dict(config.training, raw.get("training"))
        _merge_dict(config.report, raw.get("report"))
    else:
        logger.warning(f"Config file not found at {path}, using defaults.")

    # --- Apply CLI overrides ---
    if cli_overrides:
        # Map common CLI flat keys to nested config fields
        override_map = {
            "raw": ("paths", "raw_data"),
            "processed": ("paths", "processed_data"),
            "output": ("paths", "output"),
            "model_path": ("inference", "model"),
            "batch_size": ("inference", "batch_size"),
            "min_confidence": ("inference", "min_confidence"),
            "output_format": ("inference", "output_format"),
        }
        for cli_key, value in cli_overrides.items():
            if value is None:
                continue
            if cli_key in override_map:
                section_name, field_name = override_map[cli_key]
                section = getattr(config, section_name)
                setattr(section, field_name, value)

    return config
