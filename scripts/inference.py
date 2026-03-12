"""
scripts/inference.py
CLI for running inference with a fine-tuned LLM.

Usage:
    # Single prompt
    python scripts/inference.py --model_path ./outputs/mistral-qlora \\
        --prompt "What is the capital of France?"

    # Interactive chat
    python scripts/inference.py --model_path ./outputs/mistral-qlora --interactive

    # Streaming output
    python scripts/inference.py --model_path ./outputs/mistral-qlora \\
        --prompt "Write a poem about AI" --stream
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.inference.generate import LLMInference
from src.utils.logger import get_logger, log_step

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with a fine-tuned LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to fine-tuned model (merged or adapter directory)",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (required for PEFT adapter-only loading)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Instruction / question to send to the model",
    )
    parser.add_argument(
        "--input_text",
        type=str,
        default=None,
        help="Optional context to accompany the prompt",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive chat session",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream output tokens as they are generated",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0 = greedy, 1 = random)",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load model in 4-bit quantization",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load Model ─────────────────────────────────────────────
    log_step("Loading Model for Inference")
    llm = LLMInference(
        model_path=args.model_path,
        base_model_name=args.base_model,
        load_in_4bit=args.load_in_4bit,
    )

    # ── Interactive Mode ───────────────────────────────────────
    if args.interactive:
        llm.interactive_chat()
        return

    # ── Single Prompt ──────────────────────────────────────────
    if not args.prompt:
        logger.error("Provide --prompt or use --interactive mode.")
        sys.exit(1)

    logger.info(f"Prompt: {args.prompt}")

    if args.stream:
        print("\nAssistant: ", end="", flush=True)
        for token in llm.generate_stream(
            instruction=args.prompt,
            input_text=args.input_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        ):
            print(token, end="", flush=True)
        print()
    else:
        response = llm.generate(
            instruction=args.prompt,
            input_text=args.input_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"\nAssistant:\n{response}\n")


if __name__ == "__main__":
    main()
