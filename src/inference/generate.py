"""
src/inference/generate.py
Inference module for fine-tuned LLMs — supports both adapter-only and merged models.
"""

from typing import Iterator, List, Optional, Union

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
    pipeline,
)
from threading import Thread

from src.data.prompt_templates import detect_template_from_model_name, format_prompt
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LLMInference:
    """
    Inference wrapper for fine-tuned LLMs.

    Supports:
    - LoRA adapter loading (PEFT)
    - Merged model loading
    - Streaming generation
    - Batch generation
    """

    def __init__(
        self,
        model_path: str,
        base_model_name: Optional[str] = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        torch_dtype: str = "float16",
        device_map: str = "auto",
    ):
        """
        Load a fine-tuned model for inference.

        Args:
            model_path: Path to saved adapter OR merged model.
            base_model_name: Required if model_path is an adapter (PEFT only).
            load_in_4bit: Enable 4-bit quantization for inference.
            load_in_8bit: Enable 8-bit quantization for inference.
            torch_dtype: Weight precision.
            device_map: Device allocation.
        """
        self.model_path = model_path
        self.base_model_name = base_model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading model from: [cyan]{model_path}[/cyan]")

        dtype = getattr(torch, torch_dtype)

        # ── Quantization for inference ────────────────────────
        bnb_config = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        # ── Load tokenizer ────────────────────────────────────
        tokenizer_source = base_model_name or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Load model ────────────────────────────────────────
        if base_model_name:
            # Adapter mode: load base + LoRA adapter
            logger.info(f"Adapter mode — base: {base_model_name}")
            base = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=bnb_config,
                torch_dtype=dtype if not bnb_config else None,
                device_map=device_map,
            )
            self.model = PeftModel.from_pretrained(base, model_path)
        else:
            # Merged model mode
            logger.info("Merged model mode")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                torch_dtype=dtype if not bnb_config else None,
                device_map=device_map,
            )

        self.model.eval()
        logger.info("[success]Model ready for inference[/success]")

        # Auto-detect prompt template
        self.template = detect_template_from_model_name(
            base_model_name or model_path
        )
        logger.info(f"Prompt template: [cyan]{self.template}[/cyan]")

    def generate(
        self,
        instruction: str,
        input_text: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        repetition_penalty: float = 1.1,
    ) -> str:
        """
        Generate a response for a single instruction.

        Args:
            instruction: The user instruction / question.
            input_text: Optional context for the instruction.
            max_new_tokens: Maximum response length in tokens.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            top_k: Top-k sampling.
            do_sample: Use sampling (True) or greedy (False).
            repetition_penalty: Penalize repeated tokens.

        Returns:
            Generated response string.
        """
        prompt = format_prompt(
            instruction=instruction,
            input_text=input_text,
            template=self.template,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode new tokens only
        input_len = inputs["input_ids"].shape[1]
        new_tokens = output[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate_stream(
        self,
        instruction: str,
        input_text: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """
        Stream generated tokens one-by-one (for real-time display).

        Yields:
            Individual decoded tokens as strings.
        """
        prompt = format_prompt(
            instruction=instruction,
            input_text=input_text,
            template=self.template,
        )

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for text in streamer:
            yield text

        thread.join()

    def batch_generate(
        self,
        instructions: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.1,
    ) -> List[str]:
        """
        Generate responses for a list of instructions.

        Returns:
            List of response strings.
        """
        logger.info(f"Batch generating {len(instructions)} responses...")
        return [
            self.generate(instr, max_new_tokens=max_new_tokens, temperature=temperature)
            for instr in instructions
        ]

    def interactive_chat(self) -> None:
        """Launch an interactive CLI chat loop."""
        from rich.console import Console
        console = Console()

        console.print("\n[bold cyan]🦙 LLM Chat — type 'quit' to exit[/bold cyan]\n")

        while True:
            try:
                user_input = input("You: ").strip()
                if user_input.lower() in ("quit", "exit", "q"):
                    console.print("[yellow]Goodbye![/yellow]")
                    break
                if not user_input:
                    continue

                console.print("[cyan]Assistant:[/cyan] ", end="")
                for token in self.generate_stream(user_input):
                    print(token, end="", flush=True)
                print()

            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
                break
