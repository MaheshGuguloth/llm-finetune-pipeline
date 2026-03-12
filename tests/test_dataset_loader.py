"""
tests/test_dataset_loader.py
Unit tests for dataset loading and prompt formatting.
"""

import pytest
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────────
# Prompt Template Tests
# ─────────────────────────────────────────────────────────────

class TestPromptTemplates:
    def test_alpaca_format_with_output(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="What is 2+2?",
            output="4",
            template="alpaca",
        )
        assert "### Instruction:" in result
        assert "What is 2+2?" in result
        assert "### Response:" in result
        assert "4" in result

    def test_alpaca_format_without_output(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="What is 2+2?",
            template="alpaca",
        )
        assert "### Instruction:" in result
        assert "### Response:" in result
        assert result.endswith("### Response:\n")

    def test_alpaca_format_with_input(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Summarize this",
            output="Summary here",
            input_text="Long text...",
            template="alpaca",
        )
        assert "### Input:" in result
        assert "Long text..." in result

    def test_mistral_format(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Hello!",
            output="Hi there!",
            template="mistral",
        )
        assert "[INST]" in result
        assert "[/INST]" in result
        assert "Hello!" in result
        assert "Hi there!" in result

    def test_llama2_format(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Tell me a joke",
            output="Why did the chicken...",
            template="llama2",
        )
        assert "<<SYS>>" in result
        assert "[INST]" in result
        assert "Tell me a joke" in result

    def test_invalid_template_raises(self):
        from src.data.prompt_templates import format_prompt
        with pytest.raises(ValueError, match="Unknown template"):
            format_prompt("test", template="nonexistent")

    def test_template_auto_detection_mistral(self):
        from src.data.prompt_templates import detect_template_from_model_name
        assert detect_template_from_model_name("mistralai/Mistral-7B-Instruct-v0.2") == "mistral"

    def test_template_auto_detection_llama2(self):
        from src.data.prompt_templates import detect_template_from_model_name
        assert detect_template_from_model_name("meta-llama/Llama-2-7b-chat-hf") == "llama2"

    def test_template_auto_detection_llama3(self):
        from src.data.prompt_templates import detect_template_from_model_name
        assert detect_template_from_model_name("meta-llama/Meta-Llama-3-8B") == "llama3"

    def test_template_auto_detection_unknown(self):
        from src.data.prompt_templates import detect_template_from_model_name
        assert detect_template_from_model_name("some-unknown-model") == "alpaca"


# ─────────────────────────────────────────────────────────────
# Dataset Row Formatting Tests
# ─────────────────────────────────────────────────────────────

class TestDatasetFormatting:
    def test_format_alpaca_row(self):
        from src.data.dataset_loader import format_alpaca_row
        row = {
            "instruction": "Translate to French",
            "input": "Hello",
            "output": "Bonjour",
        }
        result = format_alpaca_row(row, template="alpaca")
        assert "text" in result
        assert "Translate to French" in result["text"]
        assert "Bonjour" in result["text"]

    def test_format_alpaca_row_no_input(self):
        from src.data.dataset_loader import format_alpaca_row
        row = {
            "instruction": "Write a haiku",
            "input": "",
            "output": "Cherry blossoms fall...",
        }
        result = format_alpaca_row(row, template="alpaca")
        assert "### Input:" not in result["text"]

    def test_format_sharegpt_row(self):
        from src.data.dataset_loader import format_sharegpt_row
        row = {
            "conversations": [
                {"from": "human", "value": "Hello!"},
                {"from": "gpt", "value": "Hi there!"},
            ]
        }
        result = format_sharegpt_row(row)
        assert "### Human:" in result["text"]
        assert "### Assistant:" in result["text"]

    def test_get_formatter_alpaca(self):
        from src.data.dataset_loader import get_formatter
        formatter = get_formatter("tatsu-lab/alpaca", "alpaca")
        assert callable(formatter)

    def test_get_formatter_sharegpt(self):
        from src.data.dataset_loader import get_formatter
        formatter = get_formatter("sharegpt_dataset", "mistral")
        assert callable(formatter)


# ─────────────────────────────────────────────────────────────
# Config Parser Tests
# ─────────────────────────────────────────────────────────────

class TestConfigParser:
    def test_load_config(self, tmp_path):
        from src.utils.config_parser import load_config
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(
            "model:\n  name: test-model\ntraining:\n  num_epochs: 5\n"
        )
        config = load_config(str(config_file))
        assert config.model.name == "test-model"
        assert config.training.num_epochs == 5

    def test_config_dot_access(self, tmp_path):
        from src.utils.config_parser import load_config
        config_file = tmp_path / "config.yaml"
        config_file.write_text("lora:\n  r: 16\n  alpha: 32\n")
        config = load_config(str(config_file))
        assert config.lora.r == 16
        assert config.lora.alpha == 32

    def test_config_get_with_default(self, tmp_path):
        from src.utils.config_parser import load_config
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model:\n  name: test\n")
        config = load_config(str(config_file))
        assert config.get("nonexistent", "default_value") == "default_value"

    def test_deep_merge(self):
        from src.utils.config_parser import deep_merge
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 99, "z": 100}, "c": 4}
        result = deep_merge(base, override)
        assert result["a"]["x"] == 1      # from base
        assert result["a"]["y"] == 99     # overridden
        assert result["a"]["z"] == 100    # new from override
        assert result["b"] == 3           # from base
        assert result["c"] == 4           # new from override

    def test_missing_config_raises(self):
        from src.utils.config_parser import load_config
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_config_to_dict(self, tmp_path):
        from src.utils.config_parser import load_config
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model:\n  name: test\ntraining:\n  lr: 0.001\n")
        config = load_config(str(config_file))
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["model"]["name"] == "test"
