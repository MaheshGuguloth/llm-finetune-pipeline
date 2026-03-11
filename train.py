"""
scripts/train.py
CLI entry point for the LLM fine-tuning pipeline.

Usage:
    python scripts/train.py --config configs/mistral_qlora.yaml
    python scripts/train.py --config configs/llama2_lora.yaml --max_samples 5000
    python scripts/train.py --config configs/mistral_qlora.yaml --no_wandb
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.training.trainer import FineTuningPipeline
from src.utils.config_parser import load_config
from src.utils.logger import get_logger, log_step

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM Fine-Tuning Pipeline (LoRA/QLoRA)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # QLoRA fine-tune Mistral-7B on Alpaca
  python scripts/train.py --config configs/mistral_qlora.yaml

  # LoRA fine-tune LLaMA-2-7B, limit to 5k samples
  python scripts/train.py --config configs/llama2_lora.yaml --max_samples 5000

  # Disable W&B tracking
  python scripts/train.py --config configs/mistral_qlora.yaml --no_wandb
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (e.g., configs/mistral_qlora.yaml)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Override max_samples in config",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory in config",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable W&B tracking",
    )
    parser.add_argument(
        "--merge_adapter",
        action="store_true",
        help="After training, merge LoRA adapter into base model",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load Config ───────────────────────────────────────────
    logger.info(f"Loading config: {args.config}")
    config = load_config(args.config)

    # Apply CLI overrides
    if args.max_samples:
        config.dataset.max_samples = args.max_samples
        logger.info(f"Overriding max_samples → {args.max_samples}")

    if args.output_dir:
        config.training.output_dir = args.output_dir
        logger.info(f"Overriding output_dir → {args.output_dir}")

    if args.no_wandb:
        config.training.report_to = "none"
        logger.info("W&B tracking disabled")

    # ── Validate Environment ──────────────────────────────────
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token)
        logger.info("HuggingFace login successful")
    else:
        logger.warning(
            "No HF_TOKEN found. Public models only. "
            "Set HF_TOKEN in .env for gated models (LLaMA-2, etc.)"
        )

    # ── Run Pipeline ──────────────────────────────────────────
    log_step("Initializing Fine-Tuning Pipeline")
    pipeline = FineTuningPipeline(config)
    pipeline.run()

    # ── Optionally Merge Adapter ──────────────────────────────
    if args.merge_adapter:
        log_step("Merging LoRA Adapter into Base Model")
        from src.training.lora_config import merge_and_save_adapter

        merged_output = config.training.output_dir + "-merged"
        merge_and_save_adapter(
            base_model_name=config.model.name,
            adapter_path=config.training.output_dir,
            output_path=merged_output,
        )
        logger.info(f"[success]Merged model saved to: {merged_output}[/success]")

    log_step("Training Complete!")


if __name__ == "__main__":
    main()
