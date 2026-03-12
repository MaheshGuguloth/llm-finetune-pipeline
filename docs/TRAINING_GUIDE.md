# Training Guide

## Hardware Requirements

| Setup | GPU | VRAM | Speed |
|---|---|---|---|
| QLoRA 4-bit (Mistral-7B) | RTX 3090/4090, T4 | 6–10 GB | Medium |
| LoRA FP16 (Mistral-7B) | A100 40GB, A6000 | 14–18 GB | Fast |
| QLoRA 4-bit (LLaMA-2-7B) | RTX 3090, T4 | 6–10 GB | Medium |
| LoRA FP16 (LLaMA-2-13B) | A100 80GB | 28–35 GB | Fast |

For free GPU access: **Google Colab Pro**, **Kaggle Notebooks** (T4/P100), or **Lambda Labs**.

---

## Dataset Preparation

### Option 1: Use a HuggingFace Dataset

Any dataset with `instruction` + `output` columns works out of the box:

```python
# Alpaca (52k examples)
dataset_name = "tatsu-lab/alpaca"

# Dolly (15k examples, commercial use ok)
dataset_name = "databricks/databricks-dolly-15k"

# OpenHermes (1M+ examples)
dataset_name = "teknium/OpenHermes-2.5"
```

### Option 2: Use Your Own Data

Prepare a `data.jsonl` file in Alpaca format:

```jsonl
{"instruction": "What is photosynthesis?", "input": "", "output": "Photosynthesis is..."}
{"instruction": "Summarize this text", "input": "The article says...", "output": "The key points are..."}
```

Then point your config to it:
```yaml
dataset:
  name: "./data/my_data.jsonl"
```

### Data Quality Tips

- **Minimum 1,000 examples** for meaningful fine-tuning
- **5,000–50,000 examples** recommended for good results
- **Consistent format** across all examples
- **Diverse instructions** prevent overfitting
- **High quality outputs** — garbage in, garbage out
- **Max sequence length** — filter out examples > 2048 tokens

---

## Hyperparameter Tuning Guide

### LoRA Rank (`r`)

| r value | Use case | Parameters |
|---|---|---|
| 4–8 | Quick experiments, very constrained memory | Minimal |
| 16 | Good default for most tasks | Balanced |
| 32–64 | Complex tasks, more data | More |
| 128+ | Near full fine-tune quality | Many |

**Rule of thumb**: Start with `r=16`, increase if underfitting.

### LoRA Alpha

Set `alpha = 2 * r` as a starting point. Alpha controls the magnitude of LoRA updates — higher alpha = stronger adaptation.

### Learning Rate

| Optimizer | Recommended LR |
|---|---|
| `paged_adamw_32bit` (QLoRA) | `1e-4` to `3e-4` |
| `adamw_torch` (LoRA FP16) | `5e-5` to `2e-4` |

### Batch Size & Gradient Accumulation

Effective batch size = `per_device_batch_size × gradient_accumulation_steps × num_GPUs`

Aim for effective batch size of **32–128**. Example for single GPU with 8GB VRAM:
```yaml
per_device_train_batch_size: 2
gradient_accumulation_steps: 16
# Effective batch size = 32
```

### Number of Epochs

- **1–2 epochs**: Good starting point, prevents overfitting
- **3 epochs**: Standard for most datasets
- **5+ epochs**: Risk of overfitting, use carefully

---

## Merging LoRA Weights

After training, you can merge the LoRA adapter into the base model for faster inference (no PEFT overhead):

```bash
python scripts/train.py --config configs/mistral_qlora.yaml --merge_adapter
```

Or programmatically:

```python
from src.training.lora_config import merge_and_save_adapter

merge_and_save_adapter(
    base_model_name="mistralai/Mistral-7B-Instruct-v0.2",
    adapter_path="./outputs/mistral-qlora-alpaca",
    output_path="./outputs/mistral-qlora-alpaca-merged",
)
```

The merged model can be used without PEFT installed and is compatible with standard `AutoModelForCausalLM`.

---

## Pushing to HuggingFace Hub

### Push Adapter Only (Recommended — small file size)

```yaml
# In your config:
training:
  push_to_hub: true
  hub_model_id: "your-username/mistral-7b-finetuned"
```

```bash
python scripts/train.py --config configs/mistral_qlora.yaml
```

### Push Merged Model

```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="./outputs/mistral-qlora-alpaca-merged",
    repo_id="your-username/mistral-7b-merged",
    repo_type="model",
)
```

---

## Common Issues & Solutions

### OOM (Out of Memory)

1. Reduce `per_device_train_batch_size` to 1–2
2. Enable `gradient_checkpointing: true`
3. Reduce `max_seq_length` to 512 or 1024
4. Use `quantization: "4bit"` (QLoRA)
5. Add `torch.cuda.empty_cache()` between steps

### Loss is NaN

1. Lower learning rate (try `5e-5`)
2. Ensure tokenizer pad_token is set
3. Check for empty/corrupted training examples
4. Reduce max_grad_norm to `0.1`

### Very Slow Training

1. Enable `group_by_length: true` in TrainingArguments
2. Increase `dataloader_num_workers`
3. Use Flash Attention 2: `use_flash_attention: true`
4. Reduce logging frequency

### Model Doesn't Improve

1. Check that LoRA is applied to the right modules (use `model.print_trainable_parameters()`)
2. Increase LoRA rank (`r=32` or `r=64`)
3. Add more target modules (include MLP layers)
4. Increase dataset size or quality
5. Train for more epochs

---

## Monitoring Training

### W&B Dashboard

Set your API key in `.env`:
```
WANDB_API_KEY=your_key_here
```

Key metrics to watch:
- **train/loss**: Should steadily decrease
- **eval/loss**: Should decrease — if increasing, overfitting
- **train/learning_rate**: Should follow your LR schedule
- **GPU memory**: Watch for gradual increase (memory leak indicator)

### TensorBoard

Change `report_to` in config:
```yaml
training:
  report_to: "tensorboard"
```

```bash
tensorboard --logdir ./outputs/mistral-qlora-alpaca/runs
```
