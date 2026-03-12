"""
scripts/evaluate.py
CLI for evaluating a fine-tuned model with ROUGE, BERTScore, and Perplexity.

Usage:
    python scripts/evaluate.py --model_path ./outputs/mistral-qlora --dataset tatsu-lab/alpaca
    python scripts/evaluate.py --model_path ./outputs/mistral-qlora --dataset tatsu-lab/alpaca \\
        --split test --max_samples 200 --no_bertscore
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluation.evaluator import LLMEvaluator
from src.utils.logger import get_logger, log_step

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to fine-tuned model (merged or adapter)",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (required if model_path is a PEFT adapter)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="tatsu-lab/alpaca",
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split (train/test/validation)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=200,
        help="Number of samples to evaluate (default: 200)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Max tokens to generate per response",
    )
    parser.add_argument(
        "--no_bertscore",
        action="store_true",
        help="Skip BERTScore computation (faster)",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load model in 4-bit for memory efficiency",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Save evaluation results to JSON file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    log_step("LLM Evaluation Pipeline")

    # ── Load Model ─────────────────────────────────────────────
    logger.info(f"Loading model: {args.model_path}")

    import torch
    dtype = torch.float16

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, quantization_config=bnb, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=dtype, device_map="auto"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load Dataset ───────────────────────────────────────────
    logger.info(f"Loading dataset: {args.dataset} (split={args.split})")
    dataset = load_dataset(args.dataset, split=args.split)

    # ── Evaluate ───────────────────────────────────────────────
    evaluator = LLMEvaluator(model=model, tokenizer=tokenizer)
    results = evaluator.evaluate(
        dataset=dataset,
        model_name=args.model_path,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        compute_bertscore=not args.no_bertscore,
    )

    # ── Save Results ───────────────────────────────────────────
    if args.output_file:
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {args.output_file}")

    log_step("Evaluation Complete")
    return results


if __name__ == "__main__":
    main()
