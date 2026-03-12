"""
src/evaluation/evaluator.py
Evaluation metrics: ROUGE, BERTScore, and Perplexity for fine-tuned LLMs.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
from datasets import Dataset
from evaluate import load as load_metric
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.data.prompt_templates import detect_template_from_model_name, format_prompt
from src.utils.logger import get_logger, log_step

logger = get_logger(__name__)


class LLMEvaluator:
    """
    Comprehensive evaluation suite for fine-tuned language models.

    Metrics:
    - ROUGE-1, ROUGE-2, ROUGE-L (lexical overlap)
    - BERTScore F1 (semantic similarity)
    - Perplexity (language modeling quality)
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

        # Load metrics lazily
        self._rouge = None
        self._bertscore = None

    @property
    def rouge(self):
        if self._rouge is None:
            self._rouge = load_metric("rouge")
        return self._rouge

    @property
    def bertscore(self):
        if self._bertscore is None:
            self._bertscore = load_metric("bertscore")
        return self._bertscore

    # ─────────────────────────────────────────────────────────
    # Generation
    # ─────────────────────────────────────────────────────────

    def generate_responses(
        self,
        prompts: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        do_sample: bool = False,
        batch_size: int = 4,
    ) -> List[str]:
        """
        Generate model responses for a list of prompts.

        Args:
            prompts: List of formatted prompt strings.
            max_new_tokens: Max tokens to generate per response.
            temperature: Sampling temperature (lower = more deterministic).
            do_sample: Use sampling vs greedy decoding.
            batch_size: Number of prompts to process at once.

        Returns:
            List of generated response strings.
        """
        all_responses = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]

            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Decode only the new tokens (strip the input prompt)
            for j, output in enumerate(outputs):
                input_len = inputs["input_ids"][j].shape[0]
                generated = output[input_len:]
                decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
                all_responses.append(decoded.strip())

            logger.info(f"Generated {min(i + batch_size, len(prompts))}/{len(prompts)} responses")

        return all_responses

    # ─────────────────────────────────────────────────────────
    # Metrics
    # ─────────────────────────────────────────────────────────

    def compute_rouge(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores."""
        result = self.rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True,
        )
        return {
            "rouge1": round(result["rouge1"], 4),
            "rouge2": round(result["rouge2"], 4),
            "rougeL": round(result["rougeL"], 4),
        }

    def compute_bertscore(
        self,
        predictions: List[str],
        references: List[str],
        lang: str = "en",
    ) -> Dict[str, float]:
        """Compute BERTScore precision, recall, and F1."""
        result = self.bertscore.compute(
            predictions=predictions,
            references=references,
            lang=lang,
            device=self.device,
        )
        return {
            "bertscore_precision": round(sum(result["precision"]) / len(result["precision"]), 4),
            "bertscore_recall": round(sum(result["recall"]) / len(result["recall"]), 4),
            "bertscore_f1": round(sum(result["f1"]) / len(result["f1"]), 4),
        }

    def compute_perplexity(
        self,
        texts: List[str],
        batch_size: int = 4,
        max_length: int = 2048,
    ) -> float:
        """
        Compute average perplexity over a list of texts.
        Lower is better — indicates better language modeling quality.
        """
        total_loss = 0.0
        total_tokens = 0

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encodings = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encodings, labels=encodings["input_ids"])
                loss = outputs.loss
                num_tokens = encodings["attention_mask"].sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        return round(perplexity, 4)

    # ─────────────────────────────────────────────────────────
    # Full Evaluation Pipeline
    # ─────────────────────────────────────────────────────────

    def evaluate(
        self,
        dataset: Dataset,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        max_samples: int = 200,
        max_new_tokens: int = 256,
        compute_bertscore: bool = True,
    ) -> Dict[str, float]:
        """
        Run full evaluation on a dataset.

        Args:
            dataset: HuggingFace Dataset with "instruction", "output" columns.
            model_name: Used for auto-detecting prompt template.
            max_samples: Limit evaluation to N samples.
            max_new_tokens: Max generation length.
            compute_bertscore: Whether to compute BERTScore (slower).

        Returns:
            Dictionary of all metric scores.
        """
        log_step("Running Evaluation")

        # Sample dataset
        if max_samples and len(dataset) > max_samples:
            dataset = dataset.shuffle(seed=42).select(range(max_samples))
        logger.info(f"Evaluating on {len(dataset)} examples")

        # Build prompts (no output, inference mode)
        template = detect_template_from_model_name(model_name)
        prompts = [
            format_prompt(
                instruction=row.get("instruction", row.get("text", "")),
                input_text=row.get("input", None),
                template=template,
            )
            for row in dataset
        ]
        references = [row.get("output", row.get("text", "")) for row in dataset]

        # Generate responses
        logger.info("Generating model responses...")
        predictions = self.generate_responses(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
        )

        # Compute metrics
        results = {}

        logger.info("Computing ROUGE scores...")
        results.update(self.compute_rouge(predictions, references))

        if compute_bertscore:
            logger.info("Computing BERTScore...")
            results.update(self.compute_bertscore(predictions, references))

        logger.info("Computing perplexity...")
        results["perplexity"] = self.compute_perplexity(
            [row.get("text", "") for row in dataset]
        )

        # Print results
        self._print_results(results)
        return results

    def _print_results(self, results: Dict[str, float]) -> None:
        from rich.table import Table
        from src.utils.logger import console

        table = Table(title="Evaluation Results", show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="bold white")

        for metric, score in results.items():
            table.add_row(metric, str(score))

        console.print(table)
