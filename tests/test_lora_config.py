"""
tests/test_lora_config.py
Unit tests for LoRA/QLoRA configuration and BitsAndBytes setup.
"""

import pytest
from unittest.mock import MagicMock, patch
from src.utils.config_parser import Config


def make_config(quantization=None, r=16, alpha=32):
    """Helper to build a minimal Config object."""
    return Config({
        "model": {
            "name": "mistralai/Mistral-7B-Instruct-v0.2",
            "quantization": quantization,
            "torch_dtype": "float16",
            "trust_remote_code": True,
            "device_map": "auto",
            "bnb_4bit_compute_dtype": "float16",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        "lora": {
            "r": r,
            "alpha": alpha,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj", "v_proj"],
        },
        "training": {
            "gradient_checkpointing": True,
        },
    })


class TestBnBConfig:
    def test_no_quantization_returns_none(self):
        from src.training.lora_config import get_bnb_config
        config = make_config(quantization=None)
        result = get_bnb_config(config.model)
        assert result is None

    def test_4bit_config(self):
        from src.training.lora_config import get_bnb_config
        from transformers import BitsAndBytesConfig
        config = make_config(quantization="4bit")
        result = get_bnb_config(config.model)
        assert result is not None
        assert isinstance(result, BitsAndBytesConfig)
        assert result.load_in_4bit is True

    def test_8bit_config(self):
        from src.training.lora_config import get_bnb_config
        from transformers import BitsAndBytesConfig
        config = make_config(quantization="8bit")
        result = get_bnb_config(config.model)
        assert result is not None
        assert result.load_in_8bit is True

    def test_invalid_quantization_raises(self):
        from src.training.lora_config import get_bnb_config
        config = make_config(quantization="16bit")
        with pytest.raises(ValueError, match="Unknown quantization"):
            get_bnb_config(config.model)


class TestLoRAConfig:
    def test_lora_rank_and_alpha(self):
        """LoRA rank and alpha are correctly read from config."""
        config = make_config(r=64, alpha=128)
        assert config.lora.r == 64
        assert config.lora.alpha == 128

    def test_target_modules_is_list(self):
        config = make_config()
        assert isinstance(list(config.lora.target_modules), list)
        assert "q_proj" in config.lora.target_modules

    def test_lora_dropout_range(self):
        config = make_config()
        assert 0.0 <= config.lora.dropout <= 1.0

    def test_peft_lora_config_creation(self):
        """PeftLoraConfig is built correctly without loading a real model."""
        from peft import LoraConfig, TaskType
        config = make_config()
        lc = config.lora
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lc.r,
            lora_alpha=lc.alpha,
            lora_dropout=lc.dropout,
            bias=lc.bias,
            target_modules=list(lc.target_modules),
            inference_mode=False,
        )
        assert peft_cfg.r == 16
        assert peft_cfg.lora_alpha == 32
        assert peft_cfg.lora_dropout == 0.05
        assert "q_proj" in peft_cfg.target_modules
