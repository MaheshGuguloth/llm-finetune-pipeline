"""
src/training/lora_config.py
LoRA and QLoRA model setup using HuggingFace PEFT + BitsAndBytes.
"""

from typing import Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.config_parser import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_bnb_config(model_config: Config) -> Optional[BitsAndBytesConfig]:
    """
    Build BitsAndBytes quantization config for QLoRA.

    Args:
        model_config: Model section of the pipeline config.

    Returns:
        BitsAndBytesConfig if quantization is requested, else None.
    """
    quant = getattr(model_config, "quantization", None)
    if quant is None:
        return None

    if quant == "4bit":
        compute_dtype = getattr(model_config, "bnb_4bit_compute_dtype", "float16")
        quant_type = getattr(model_config, "bnb_4bit_quant_type", "nf4")
        double_quant = getattr(model_config, "bnb_4bit_use_double_quant", True)

        logger.info(
            f"4-bit QLoRA: compute_dtype={compute_dtype}, "
            f"quant_type={quant_type}, double_quant={double_quant}"
        )
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=double_quant,
        )

    elif quant == "8bit":
        logger.info("8-bit quantization enabled")
        return BitsAndBytesConfig(load_in_8bit=True)

    else:
        raise ValueError(f"Unknown quantization mode: '{quant}'. Use '4bit', '8bit', or null.")


def load_model_and_tokenizer(config: Config):
    """
    Load the base model and tokenizer from HuggingFace Hub.

    Args:
        config: Full pipeline config.

    Returns:
        Tuple of (model, tokenizer).
    """
    model_name = config.model.name
    logger.info(f"Loading model: [cyan]{model_name}[/cyan]")

    # ── Tokenizer ────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=getattr(config.model, "trust_remote_code", True),
        padding_side="right",    # Important for causal LM training
    )

    # Ensure pad token is set (many models don't have one)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("Set pad_token = eos_token")

    # ── Quantization Config ───────────────────────────────────
    bnb_config = get_bnb_config(config.model)

    # ── Torch dtype ───────────────────────────────────────────
    torch_dtype_str = getattr(config.model, "torch_dtype", "float16")
    torch_dtype = getattr(torch, torch_dtype_str)

    # ── Load Model ────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch_dtype if bnb_config is None else None,
        device_map=getattr(config.model, "device_map", "auto"),
        trust_remote_code=getattr(config.model, "trust_remote_code", True),
        attn_implementation=(
            "flash_attention_2"
            if getattr(config.model, "use_flash_attention", False)
            else "eager"
        ),
    )

    logger.info(
        f"Model loaded | Params: {model.num_parameters():,} | "
        f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    return model, tokenizer


def apply_lora(model, config: Config):
    """
    Apply LoRA adapters to the base model using PEFT.

    Args:
        model: Loaded base model.
        config: Full pipeline config.

    Returns:
        PEFT model with LoRA adapters attached.
    """
    lora_cfg = config.lora

    # Prepare for k-bit training (required for QLoRA)
    quant = getattr(config.model, "quantization", None)
    if quant in ("4bit", "8bit"):
        logger.info("Preparing model for k-bit training...")
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=getattr(
                config.training, "gradient_checkpointing", True
            ),
        )

    # Build LoRA config
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        bias=getattr(lora_cfg, "bias", "none"),
        target_modules=list(lora_cfg.target_modules),
        inference_mode=False,
    )

    # Apply adapters
    model = get_peft_model(model, peft_config)

    trainable, total = model.get_nb_trainable_parameters()
    logger.info(
        f"LoRA applied | Trainable params: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )
    model.print_trainable_parameters()

    return model, peft_config


def merge_and_save_adapter(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    torch_dtype: str = "float16",
) -> None:
    """
    Merge LoRA adapter weights into the base model and save the full model.
    Use this after training for efficient inference (no PEFT overhead).

    Args:
        base_model_name: HuggingFace model name or local path.
        adapter_path: Path to saved LoRA adapter checkpoint.
        output_path: Where to save the merged model.
        torch_dtype: Precision for the merged model.
    """
    from peft import PeftModel

    logger.info("Merging LoRA adapter into base model...")

    dtype = getattr(torch, torch_dtype)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()

    logger.info(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    logger.info("[success]Merge complete![/success]")
