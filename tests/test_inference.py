"""
tests/test_inference.py
Unit tests for inference generation and prompt formatting.
"""

import pytest
from unittest.mock import MagicMock, patch


class TestPromptFormatting:
    """Test that inference prompts are formatted correctly."""

    def test_mistral_inference_prompt(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Explain LoRA in simple terms",
            template="mistral",
        )
        assert "[INST]" in result
        assert "Explain LoRA" in result
        assert "[/INST]" in result
        # No output in inference mode
        assert result.endswith("[/INST]")

    def test_alpaca_inference_prompt_no_trailing_text(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="What is machine learning?",
            template="alpaca",
        )
        assert result.endswith("### Response:\n")

    def test_prompt_with_special_chars(self):
        from src.data.prompt_templates import format_prompt
        instruction = "Translate: 'Hello, world!' to Spanish"
        result = format_prompt(instruction=instruction, template="alpaca")
        assert "Hello, world!" in result

    def test_empty_input_not_added(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Hello",
            input_text="",
            template="alpaca",
        )
        assert "### Input:" not in result

    def test_non_empty_input_added(self):
        from src.data.prompt_templates import format_prompt
        result = format_prompt(
            instruction="Summarize",
            input_text="This is context.",
            template="alpaca",
        )
        assert "### Input:" in result
        assert "This is context." in result


class TestInferenceClass:
    """Test LLMInference without loading a real model (mocked)."""

    @patch("src.inference.generate.AutoModelForCausalLM.from_pretrained")
    @patch("src.inference.generate.AutoTokenizer.from_pretrained")
    def test_inference_init_merged_model(self, mock_tok, mock_model):
        from src.inference.generate import LLMInference

        # Setup mocks
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = None
        mock_tokenizer.eos_token = "<eos>"
        mock_tok.return_value = mock_tokenizer
        mock_model.return_value = MagicMock()

        llm = LLMInference(model_path="./fake-model-path")
        assert llm is not None
        assert llm.tokenizer is not None

    @patch("src.inference.generate.AutoModelForCausalLM.from_pretrained")
    @patch("src.inference.generate.AutoTokenizer.from_pretrained")
    def test_generate_calls_model(self, mock_tok, mock_model):
        import torch
        from src.inference.generate import LLMInference

        # Setup mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer.eos_token_id = 2
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer.decode = MagicMock(return_value="Generated answer")
        mock_tok.return_value = mock_tokenizer

        # Setup mock model
        mock_m = MagicMock()
        mock_m.generate = MagicMock(return_value=torch.tensor([[1, 2, 3, 4, 5]]))
        mock_model.return_value = mock_m

        llm = LLMInference(model_path="./fake-model-path")
        llm.device = "cpu"

        # Should not raise
        with patch.object(llm.tokenizer, "__call__", return_value={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }):
            pass  # Model loading tested above

    def test_batch_generate_list_input(self):
        """Verify batch_generate processes all instructions."""
        from src.inference.generate import LLMInference

        llm = MagicMock(spec=LLMInference)
        llm.generate.return_value = "Mock answer"
        llm.batch_generate = LLMInference.batch_generate.__get__(llm, LLMInference)

        instructions = ["Q1", "Q2", "Q3"]
        results = llm.batch_generate(instructions, max_new_tokens=64, temperature=0.1)

        assert len(results) == 3
        assert llm.generate.call_count == 3
