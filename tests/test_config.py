"""
Unit tests for the configuration system.
"""

import pytest
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.config import load_config, PipelineConfig


class TestDefaultConfig:
    """Tests for default configuration values."""

    def test_returns_pipeline_config(self, tmp_path):
        # Load with nonexistent config file → should use defaults
        cfg = load_config(config_path=str(tmp_path / "nonexistent.yaml"))
        assert isinstance(cfg, PipelineConfig)

    def test_default_paths(self, tmp_path):
        cfg = load_config(config_path=str(tmp_path / "nonexistent.yaml"))
        assert cfg.paths.raw_data == "data/raw/reviews.csv"
        assert cfg.paths.processed_data == "data/processed/processed_reviews.csv"

    def test_default_inference(self, tmp_path):
        cfg = load_config(config_path=str(tmp_path / "nonexistent.yaml"))
        assert cfg.inference.batch_size == 32
        assert cfg.inference.max_length == 128
        assert cfg.inference.min_confidence == 0.0

    def test_default_training(self, tmp_path):
        cfg = load_config(config_path=str(tmp_path / "nonexistent.yaml"))
        assert cfg.training.epochs == 3
        assert cfg.training.seed == 42


class TestYamlLoading:
    """Tests for YAML config file loading."""

    def test_loads_custom_values(self, tmp_path):
        config_data = {
            "paths": {"raw_data": "my/custom/path.csv"},
            "inference": {"batch_size": 64, "min_confidence": 0.5},
        }
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        cfg = load_config(config_path=str(config_path))
        assert cfg.paths.raw_data == "my/custom/path.csv"
        assert cfg.inference.batch_size == 64
        assert cfg.inference.min_confidence == 0.5

    def test_partial_yaml_uses_defaults(self, tmp_path):
        config_data = {"inference": {"batch_size": 16}}
        config_path = tmp_path / "partial.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        cfg = load_config(config_path=str(config_path))
        assert cfg.inference.batch_size == 16
        # Other values should be defaults
        assert cfg.paths.raw_data == "data/raw/reviews.csv"
        assert cfg.training.epochs == 3


class TestCliOverrides:
    """Tests for CLI argument overrides."""

    def test_cli_overrides_yaml(self, tmp_path):
        config_data = {"inference": {"batch_size": 32}}
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        cfg = load_config(
            config_path=str(config_path),
            cli_overrides={"batch_size": 128}
        )
        assert cfg.inference.batch_size == 128

    def test_cli_overrides_paths(self, tmp_path):
        cfg = load_config(
            config_path=str(tmp_path / "none.yaml"),
            cli_overrides={"raw": "custom/raw.csv", "output": "custom/out.csv"}
        )
        assert cfg.paths.raw_data == "custom/raw.csv"
        assert cfg.paths.output == "custom/out.csv"

    def test_none_cli_values_ignored(self, tmp_path):
        cfg = load_config(
            config_path=str(tmp_path / "none.yaml"),
            cli_overrides={"batch_size": None, "raw": None}
        )
        # Should still have defaults
        assert cfg.inference.batch_size == 32
        assert cfg.paths.raw_data == "data/raw/reviews.csv"
