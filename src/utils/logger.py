"""
src/utils/logger.py
Structured, rich-formatted logger for the fine-tuning pipeline.
"""

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

PIPELINE_THEME = Theme(
    {
        "info": "cyan",
        "warning": "yellow",
        "error": "bold red",
        "success": "bold green",
        "step": "bold magenta",
    }
)

console = Console(theme=PIPELINE_THEME)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create a rich-formatted logger.

    Args:
        name: Logger name (usually __name__).
        level: Logging level.

    Returns:
        Configured Logger instance.
    """
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=console,
                rich_tracebacks=True,
                show_path=False,
                markup=True,
            )
        ],
        force=True,
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


def log_config(logger: logging.Logger, config_dict: dict, title: str = "Config") -> None:
    """Pretty-print a config dictionary to the logger."""
    from rich.table import Table

    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="white")

    def flatten(d: dict, prefix: str = "") -> list:
        rows = []
        for k, v in d.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                rows.extend(flatten(v, full_key))
            else:
                rows.append((full_key, str(v)))
        return rows

    for key, val in flatten(config_dict):
        table.add_row(key, val)

    console.print(table)


def log_step(message: str) -> None:
    """Log a pipeline step with visual emphasis."""
    console.print(f"\n[step]{'='*60}[/step]")
    console.print(f"[step]  {message}[/step]")
    console.print(f"[step]{'='*60}[/step]\n")
