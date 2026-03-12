"""
src/data/prompt_templates.py
Instruction-following prompt formatters for different model families.
"""

from typing import Dict, Optional


# ─────────────────────────────────────────────────────────────
# Alpaca-style instruction template (model-agnostic)
# ─────────────────────────────────────────────────────────────

ALPACA_TEMPLATE = """\
Below is an instruction that describes a task{input_section}. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}
{input_block}
### Response:
{output}"""

ALPACA_TEMPLATE_NO_OUTPUT = """\
Below is an instruction that describes a task{input_section}. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}
{input_block}
### Response:
"""


# ─────────────────────────────────────────────────────────────
# Mistral Instruct template [INST] ... [/INST]
# ─────────────────────────────────────────────────────────────

MISTRAL_TEMPLATE = "<s>[INST] {instruction}{input_block} [/INST] {output}</s>"
MISTRAL_TEMPLATE_NO_OUTPUT = "<s>[INST] {instruction}{input_block} [/INST]"


# ─────────────────────────────────────────────────────────────
# LLaMA-2 Chat template
# ─────────────────────────────────────────────────────────────

LLAMA2_TEMPLATE = """\
<s>[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

{instruction}{input_block} [/INST] {output} </s>"""

LLAMA2_TEMPLATE_NO_OUTPUT = """\
<s>[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

{instruction}{input_block} [/INST]"""


TEMPLATE_MAP = {
    "alpaca": (ALPACA_TEMPLATE, ALPACA_TEMPLATE_NO_OUTPUT),
    "mistral": (MISTRAL_TEMPLATE, MISTRAL_TEMPLATE_NO_OUTPUT),
    "llama2": (LLAMA2_TEMPLATE, LLAMA2_TEMPLATE_NO_OUTPUT),
    "llama3": (MISTRAL_TEMPLATE, MISTRAL_TEMPLATE_NO_OUTPUT),  # LLaMA-3 uses similar format
}


def format_prompt(
    instruction: str,
    output: Optional[str] = None,
    input_text: Optional[str] = None,
    template: str = "alpaca",
) -> str:
    """
    Format a prompt using the specified template.

    Args:
        instruction: The instruction / question.
        output: The expected response (None for inference).
        input_text: Optional additional context / input.
        template: Template name — "alpaca", "mistral", "llama2", "llama3".

    Returns:
        Formatted prompt string.
    """
    if template not in TEMPLATE_MAP:
        raise ValueError(
            f"Unknown template '{template}'. Choose from: {list(TEMPLATE_MAP.keys())}"
        )

    with_output_tmpl, no_output_tmpl = TEMPLATE_MAP[template]

    # Build optional input block
    input_block = ""
    input_section = ""
    if input_text and input_text.strip():
        if template == "alpaca":
            input_section = ", paired with an input that provides further context"
            input_block = f"\n### Input:\n{input_text}\n"
        else:
            input_block = f"\n\nContext: {input_text}"

    if output is not None:
        return with_output_tmpl.format(
            instruction=instruction,
            output=output,
            input_block=input_block,
            input_section=input_section,
        )
    else:
        return no_output_tmpl.format(
            instruction=instruction,
            input_block=input_block,
            input_section=input_section,
        )


def detect_template_from_model_name(model_name: str) -> str:
    """Auto-detect prompt template from model name."""
    model_name_lower = model_name.lower()
    if "mistral" in model_name_lower:
        return "mistral"
    elif "llama-3" in model_name_lower or "llama3" in model_name_lower:
        return "llama3"
    elif "llama-2" in model_name_lower or "llama2" in model_name_lower:
        return "llama2"
    else:
        return "alpaca"
