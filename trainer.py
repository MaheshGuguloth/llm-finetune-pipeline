"""
src/training/trainer.py
Core training pipeline using TRL's SFTTrainer with LoRA/QLoRA.
"""

import os
from pathlib import Path

import torch
import wandb
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig

from src.data.dataset_loader import prepare_dataset
from src.training.callbacks import (
    EarlyStoppingOnNaNCallback,
    GPUMemoryCallback,
    TrainingProgressCallback,
)
from src.training.lora_config import apply_lora, load_model_and_tokenizer
from src.utils.config_parser import Config, save_config
from src.utils.logger import get_logger, log_config, log_step

logger = get_logger(__name__)


class FineTuningPipeline:
    """
    End-to-end fine-tuning pipeline for causal LLMs.

    Usage:
        pipeline = FineTuningPipeline(config)
        pipeline.setup()
        pipeline.train()
        pipeline.save()
    """

    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.peft_config = None
        self.dataset = None

    def setup(self) -> None:
        """Initialize W&B, model, tokenizer, LoRA, and dataset."""
        log_step("Setting Up Fine-Tuning Pipeline")
        log_config(logger, self.config.to_dict(), title="Pipeline Config")

        # ── W&B ───────────────────────────────────────────────
        self._init_wandb()

        # ── Model + Tokenizer ─────────────────────────────────
        log_step("Loading Model & Tokenizer")
        self.model, self.tokenizer = load_model_and_tokenizer(self.config)

        # ── LoRA Adapters ─────────────────────────────────────
        log_step("Applying LoRA Adapters")
        self.model, self.peft_config = apply_lora(self.model, self.config)

        # ── Dataset ───────────────────────────────────────────
        log_step("Preparing Dataset")
        self.dataset = prepare_dataset(
            dataset_name=self.config.dataset.name,
            tokenizer=self.tokenizer,
            model_name=self.config.model.name,
            split=getattr(self.config.dataset, "split", "train"),
            max_samples=getattr(self.config.dataset, "max_samples", None),
            test_size=getattr(self.config.dataset, "test_size", 0.05),
            max_seq_length=self.config.training.max_seq_length,
            seed=getattr(self.config.dataset, "seed", 42),
        )

    def _init_wandb(self) -> None:
        """Initialize Weights & Biases tracking."""
        report_to = getattr(self.config.training, "report_to", "none")
        if report_to == "wandb" and os.environ.get("WANDB_API_KEY"):
            wandb_cfg = self.config.wandb
            wandb.init(
                project=wandb_cfg.project,
                name=getattr(wandb_cfg, "run_name", None),
                tags=getattr(wandb_cfg, "tags", []),
                notes=getattr(wandb_cfg, "notes", ""),
                config=self.config.to_dict(),
            )
            logger.info(f"W&B initialized: project=[cyan]{wandb_cfg.project}[/cyan]")
        else:
            logger.info("W&B tracking disabled (no API key or report_to != 'wandb')")

    def _build_training_args(self) -> TrainingArguments:
        """Build HuggingFace TrainingArguments from config."""
        tc = self.config.training
        output_dir = tc.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=tc.num_epochs,
            per_device_train_batch_size=tc.per_device_train_batch_size,
            per_device_eval_batch_size=tc.per_device_eval_batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            gradient_checkpointing=getattr(tc, "gradient_checkpointing", True),
            learning_rate=tc.learning_rate,
            weight_decay=getattr(tc, "weight_decay", 0.001),
            warmup_ratio=getattr(tc, "warmup_ratio", 0.03),
            lr_scheduler_type=getattr(tc, "lr_scheduler", "cosine"),
            optim=getattr(tc, "optimizer", "paged_adamw_32bit"),
            fp16=getattr(tc, "fp16", True),
            bf16=getattr(tc, "bf16", False),
            max_grad_norm=getattr(tc, "max_grad_norm", 0.3),
            save_steps=getattr(tc, "save_steps", 100),
            eval_steps=getattr(tc, "eval_steps", 100),
            logging_steps=getattr(tc, "logging_steps", 10),
            save_total_limit=getattr(tc, "save_total_limit", 3),
            load_best_model_at_end=getattr(tc, "load_best_model_at_end", True),
            evaluation_strategy="steps",
            report_to=getattr(tc, "report_to", "none"),
            push_to_hub=getattr(tc, "push_to_hub", False),
            hub_model_id=getattr(tc, "hub_model_id", None),
            dataloader_num_workers=2,
            group_by_length=True,           # Reduces padding, speeds up training
            remove_unused_columns=False,
        )

    def train(self) -> None:
        """Run the fine-tuning loop."""
        if self.model is None or self.dataset is None:
            raise RuntimeError("Call setup() before train().")

        log_step("Starting Training")
        training_args = self._build_training_args()

        # Save config snapshot to output dir
        save_config(self.config, f"{training_args.output_dir}/run_config.yaml")

        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=training_args,
            train_dataset=self.dataset["train"],
            eval_dataset=self.dataset["test"],
            peft_config=self.peft_config,
            dataset_text_field="text",
            max_seq_length=self.config.training.max_seq_length,
            callbacks=[
                TrainingProgressCallback(),
                GPUMemoryCallback(),
                EarlyStoppingOnNaNCallback(),
            ],
        )

        self.trainer.train()

    def save(self, output_dir: Optional[str] = None) -> None:
        """Save the fine-tuned LoRA adapter to disk."""
        if self.trainer is None:
            raise RuntimeError("Call train() before save().")

        save_dir = output_dir or self.config.training.output_dir
        log_step(f"Saving Adapter to {save_dir}")

        self.trainer.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        logger.info(f"[success]Model saved to: {save_dir}[/success]")

        if getattr(self.config.training, "push_to_hub", False):
            hub_model_id = getattr(self.config.training, "hub_model_id", None)
            if hub_model_id:
                self.trainer.push_to_hub(hub_model_id)
                logger.info(f"[success]Pushed to HuggingFace Hub: {hub_model_id}[/success]")

    def run(self) -> None:
        """Convenience method: setup + train + save in one call."""
        self.setup()
        self.train()
        self.save()
        if wandb.run:
            wandb.finish()
