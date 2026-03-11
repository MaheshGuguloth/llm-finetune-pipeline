# 🦙 LLM Fine-Tuning Pipeline (LoRA / QLoRA)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-orange)](https://github.com/huggingface/peft)

A production-ready fine-tuning pipeline for large language models (Mistral, LLaMA 2/3) using **LoRA** and **QLoRA** — efficient parameter-efficient fine-tuning techniques that enable training on consumer hardware.

---

## 📌 Features

- ✅ **LoRA & QLoRA** fine-tuning via HuggingFace PEFT
- ✅ **4-bit / 8-bit quantization** with BitsAndBytes
- ✅ **Mistral-7B** and **LLaMA-2/3** support out of the box
- ✅ **Custom dataset** ingestion (JSON, CSV, HuggingFace Hub)
- ✅ **Weights & Biases** experiment tracking
- ✅ **Evaluation** with ROUGE, BERTScore, and perplexity
- ✅ **Inference** module with merged adapter weights
- ✅ **Modular config** system (YAML-based)
- ✅ **CLI** for training, evaluation, and inference
- ✅ Full **unit tests** suite

---

## 🏗️ Project Structure

```
llm-finetune-pipeline/
├── configs/
│   ├── mistral_qlora.yaml       # QLoRA config for Mistral-7B
│   ├── llama2_lora.yaml         # LoRA config for LLaMA-2-7B
│   └── base_config.yaml         # Shared base config
├── src/
│   ├── data/
│   │   ├── dataset_loader.py    # Load & preprocess datasets
│   │   └── prompt_templates.py  # Instruction prompt formatters
│   ├── training/
│   │   ├── trainer.py           # Core SFTTrainer wrapper
│   │   ├── lora_config.py       # LoRA / QLoRA setup
│   │   └── callbacks.py         # Custom training callbacks
│   ├── evaluation/
│   │   └── evaluator.py         # ROUGE, BERTScore, perplexity
│   ├── inference/
│   │   └── generate.py          # Text generation with merged weights
│   └── utils/
│       ├── config_parser.py     # YAML config loader
│       └── logger.py            # Structured logging
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── evaluate.py              # Evaluation script
│   └── inference.py             # Inference CLI
├── notebooks/
│   └── finetune_walkthrough.ipynb
├── tests/
│   ├── test_dataset_loader.py
│   ├── test_lora_config.py
│   └── test_inference.py
├── docs/
│   └── TRAINING_GUIDE.md
├── requirements.txt
├── setup.py
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/llm-finetune-pipeline.git
cd llm-finetune-pipeline
pip install -r requirements.txt
```

### 2. Setup Environment

```bash
cp .env.example .env
# Fill in your HuggingFace token and W&B API key
```

### 3. Fine-Tune Mistral-7B with QLoRA

```bash
python scripts/train.py --config configs/mistral_qlora.yaml
```

### 4. Fine-Tune LLaMA-2-7B with LoRA

```bash
python scripts/train.py --config configs/llama2_lora.yaml
```

### 5. Evaluate

```bash
python scripts/evaluate.py \
  --model_path ./outputs/mistral-finetuned \
  --dataset alpaca \
  --split test
```

### 6. Run Inference

```bash
python scripts/inference.py \
  --model_path ./outputs/mistral-finetuned \
  --prompt "Explain the difference between LoRA and full fine-tuning."
```

---

## ⚙️ Configuration

All training parameters are controlled via YAML config files:

```yaml
# configs/mistral_qlora.yaml
model:
  name: "mistralai/Mistral-7B-Instruct-v0.2"
  quantization: "4bit"          # "4bit", "8bit", or null
  torch_dtype: "float16"

lora:
  r: 16                          # LoRA rank
  alpha: 32                      # LoRA alpha (scaling)
  dropout: 0.05
  target_modules:
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"

training:
  output_dir: "./outputs/mistral-qlora"
  num_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  max_seq_length: 2048
  warmup_ratio: 0.03
  lr_scheduler: "cosine"
  save_steps: 100
  logging_steps: 10

dataset:
  name: "tatsu-lab/alpaca"
  split: "train"
  max_samples: 10000

wandb:
  project: "llm-finetune"
  run_name: "mistral-qlora-alpaca"
```

---

## 🧠 LoRA vs QLoRA — What This Pipeline Uses

| Feature | LoRA | QLoRA |
|---|---|---|
| Base model precision | FP16/BF16 | 4-bit NF4 |
| Adapters precision | FP16 | BF16 |
| GPU memory (7B model) | ~14 GB | ~6 GB |
| Training speed | Faster | Slightly slower |
| Quality | Excellent | Near-identical |

---

## 📊 Experiment Tracking (W&B)

Training metrics are automatically logged to Weights & Biases:
- Training/validation loss
- Learning rate schedule
- GPU memory utilization
- Gradient norms

Set `WANDB_API_KEY` in your `.env` to enable.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📖 Detailed Training Guide

See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) for:
- Hardware requirements
- Dataset preparation tips
- Hyperparameter tuning guide
- Merging LoRA weights
- Pushing to HuggingFace Hub

---

## 📦 Supported Models

| Model | Config | Quantization |
|---|---|---|
| Mistral-7B-Instruct-v0.2 | `mistral_qlora.yaml` | 4-bit QLoRA |
| LLaMA-2-7B-Chat | `llama2_lora.yaml` | LoRA (FP16) |
| LLaMA-3-8B-Instruct | `llama3_qlora.yaml` | 4-bit QLoRA |

---

## 🤝 Contributing

PRs welcome! Please open an issue first to discuss major changes.

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
