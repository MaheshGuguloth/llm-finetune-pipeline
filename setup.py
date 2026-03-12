from setuptools import setup, find_packages

setup(
    name="llm-finetune-pipeline",
    version="1.0.0",
    description="Production-ready LoRA/QLoRA fine-tuning pipeline for Mistral and LLaMA models",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.38.0",
        "datasets>=2.16.0",
        "peft>=0.9.0",
        "trl>=0.7.11",
        "accelerate>=0.26.0",
        "bitsandbytes>=0.42.0",
        "evaluate>=0.4.1",
        "rouge_score>=0.1.2",
        "bert_score>=0.3.13",
        "pyyaml>=6.0.1",
        "python-dotenv>=1.0.0",
        "rich>=13.7.0",
        "wandb>=0.16.0",
        "huggingface_hub>=0.20.3",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
