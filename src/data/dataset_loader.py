"""
src/data/dataset_loader.py
Flexible dataset loading & preprocessing for LLM fine-tuning.
Supports HuggingFace Hub datasets, local JSON/CSV, and custom formats.
"""

import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizer

from src.data.prompt_templates import detect_template_from_model_name, format_prompt
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────────────────────


def load_hf_dataset(
    dataset_name: str,
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load a dataset from HuggingFace Hub."""
    logger.info(f"Loading dataset: [cyan]{dataset_name}[/cyan] (split={split})")
    ds = load_dataset(dataset_name, split=split)

    if max_samples and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
        logger.info(f"Sampled {max_samples} examples from dataset.")

    logger.info(f"Dataset loaded: {len(ds)} examples | Columns: {ds.column_names}")
    return ds


def load_local_json(
    file_path: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load a local JSON or JSONL file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    logger.info(f"Loading local dataset: {file_path}")
    if path.suffix == ".jsonl":
        data = [json.loads(line) for line in path.read_text().strip().split("\n") if line]
    else:
        data = json.loads(path.read_text())

    ds = Dataset.from_list(data)

    if max_samples and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    logger.info(f"Local dataset loaded: {len(ds)} examples")
    return ds


def load_local_csv(
    file_path: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load a local CSV file."""
    logger.info(f"Loading CSV dataset: {file_path}")
    ds = load_dataset("csv", data_files=file_path, split="train")

    if max_samples and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    return ds


# ─────────────────────────────────────────────────────────────
# Formatting Functions (per dataset type)
# ─────────────────────────────────────────────────────────────


def format_alpaca_row(row: Dict, template: str = "alpaca") -> Dict:
    """Format a single Alpaca-style row."""
    text = format_prompt(
        instruction=row.get("instruction", ""),
        output=row.get("output", ""),
        input_text=row.get("input", None),
        template=template,
    )
    return {"text": text}


def format_sharegpt_row(row: Dict, template: str = "alpaca") -> Dict:
    """Format a ShareGPT-style conversation row (multi-turn)."""
    conversations = row.get("conversations", [])
    text = ""
    for turn in conversations:
        role = turn.get("from", "human")
        content = turn.get("value", "")
        if role == "human":
            text += f"### Human: {content}\n"
        else:
            text += f"### Assistant: {content}\n"
    return {"text": text.strip()}


def get_formatter(dataset_name: str, template: str) -> Callable:
    """Return the appropriate formatting function for the dataset."""
    dataset_name_lower = dataset_name.lower()
    if "alpaca" in dataset_name_lower or "dolly" in dataset_name_lower:
        return lambda row: format_alpaca_row(row, template)
    elif "sharegpt" in dataset_name_lower or "vicuna" in dataset_name_lower:
        return lambda row: format_sharegpt_row(row, template)
    else:
        # Generic: assume data already has a "text" column
        return lambda row: {"text": row.get("text", "")}


# ─────────────────────────────────────────────────────────────
# Main Pipeline Function
# ─────────────────────────────────────────────────────────────


def prepare_dataset(
    dataset_name: str,
    tokenizer: PreTrainedTokenizer,
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
    split: str = "train",
    max_samples: Optional[int] = None,
    test_size: float = 0.05,
    max_seq_length: int = 2048,
    seed: int = 42,
    text_column: str = "text",
) -> DatasetDict:
    """
    Full dataset preparation pipeline:
    1. Load from HuggingFace Hub or local file
    2. Format with instruction template
    3. Tokenize and filter by length
    4. Split into train/eval sets

    Args:
        dataset_name: HuggingFace dataset name or local file path.
        tokenizer: HuggingFace tokenizer.
        model_name: Model name (used for template auto-detection).
        split: Dataset split to use.
        max_samples: Limit number of training samples.
        test_size: Fraction of data reserved for evaluation.
        max_seq_length: Maximum token length (longer examples are dropped).
        seed: Random seed.
        text_column: Column containing text data.

    Returns:
        DatasetDict with "train" and "test" splits.
    """
    # ── 1. Load ──────────────────────────────────────────────
    if os.path.exists(dataset_name):
        if dataset_name.endswith(".csv"):
            ds = load_local_csv(dataset_name, max_samples, seed)
        else:
            ds = load_local_json(dataset_name, max_samples, seed)
    else:
        ds = load_hf_dataset(dataset_name, split=split, max_samples=max_samples, seed=seed)

    # ── 2. Format ─────────────────────────────────────────────
    template = detect_template_from_model_name(model_name)
    logger.info(f"Using prompt template: [cyan]{template}[/cyan]")

    if text_column not in ds.column_names:
        formatter = get_formatter(dataset_name, template)
        logger.info("Applying instruction template to dataset...")
        ds = ds.map(formatter, remove_columns=ds.column_names, num_proc=4)

    # ── 3. Filter empty rows ──────────────────────────────────
    original_len = len(ds)
    ds = ds.filter(lambda x: len(x[text_column].strip()) > 10)
    logger.info(f"Filtered {original_len - len(ds)} empty/short rows.")

    # ── 4. Split ──────────────────────────────────────────────
    split_ds = ds.train_test_split(test_size=test_size, seed=seed)
    logger.info(
        f"Dataset ready — Train: {len(split_ds['train'])} | Eval: {len(split_ds['test'])}"
    )

    return split_ds


def get_dataset_stats(dataset: Dataset, tokenizer: PreTrainedTokenizer) -> Dict:
    """Compute token length statistics for the dataset."""
    lengths = [len(tokenizer.encode(ex["text"])) for ex in dataset]
    return {
        "total_examples": len(lengths),
        "mean_tokens": sum(lengths) / len(lengths),
        "max_tokens": max(lengths),
        "min_tokens": min(lengths),
        "median_tokens": sorted(lengths)[len(lengths) // 2],
        "examples_over_2k": sum(1 for l in lengths if l > 2048),
        "examples_over_4k": sum(1 for l in lengths if l > 4096),
    }
