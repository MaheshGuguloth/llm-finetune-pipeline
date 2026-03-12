"""
src/training/callbacks.py
Custom HuggingFace Trainer callbacks for the fine-tuning pipeline.
"""

import time
from typing import Dict

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.utils.logger import get_logger

logger = get_logger(__name__)


class GPUMemoryCallback(TrainerCallback):
    """Log GPU memory usage at each logging step."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Dict = None,
        **kwargs,
    ):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            logger.info(
                f"GPU Memory — Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB"
            )


class TrainingProgressCallback(TrainerCallback):
    """Rich progress display with ETA estimation."""

    def __init__(self):
        self.start_time = None
        self.total_steps = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        self.start_time = time.time()
        self.total_steps = state.max_steps
        logger.info(
            f"[step]Training started — Total steps: {self.total_steps}[/step]"
        )

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Dict = None,
        **kwargs,
    ):
        if logs and self.start_time and self.total_steps:
            elapsed = time.time() - self.start_time
            step = state.global_step
            if step > 0:
                eta_seconds = (elapsed / step) * (self.total_steps - step)
                eta_min = eta_seconds / 60

                loss = logs.get("loss", "N/A")
                lr = logs.get("learning_rate", "N/A")

                logger.info(
                    f"Step {step}/{self.total_steps} | "
                    f"Loss: {loss} | LR: {lr:.2e if isinstance(lr, float) else lr} | "
                    f"ETA: {eta_min:.1f} min"
                )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        elapsed = (time.time() - self.start_time) / 60
        logger.info(f"[success]Training complete! Total time: {elapsed:.1f} minutes[/success]")


class EarlyStoppingOnNaNCallback(TrainerCallback):
    """Stop training if loss becomes NaN or explodes."""

    def __init__(self, max_loss: float = 10.0):
        self.max_loss = max_loss

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Dict = None,
        **kwargs,
    ):
        if logs:
            loss = logs.get("loss")
            if loss is not None:
                if loss != loss:  # NaN check
                    logger.error("Loss is NaN — stopping training!")
                    control.should_training_stop = True
                elif loss > self.max_loss:
                    logger.warning(
                        f"Loss {loss:.4f} exceeds max_loss {self.max_loss} — stopping training!"
                    )
                    control.should_training_stop = True
