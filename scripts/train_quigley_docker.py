#!/usr/bin/env python3
"""
Training script for Quigley LoRA - Ottimizzato per DGX Spark Docker
"""
import os
import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset

# Configurazione
BASE_MODEL = "/workspace/quigley/models/Xortron_GGUF_Q8.gguf"
OUTPUT_DIR = "/workspace/quigley/models/quigley_lora_output"
DATASET_PATH = "/workspace/quigley/data/quigley_combined_dataset.jsonl"

# Verifica GPU
print(f"🖥️  PyTorch: {torch.__version__}")
print(f"📀 CUDA: {torch.version.cuda}")
print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Verifica che GGUF esista
if not Path(BASE_MODEL).exists():
    print(f"❌ Modello non trovato: {BASE_MODEL}")
    print("⚠️  Devi convertire Xortron da GGUF a transformers format")
    exit(1)

# Carica dataset
print("\n📚 Caricamento dataset...")
with open(DATASET_PATH) as f:
    data = [json.loads(line) for line in f]
print(f"   Caricate {len(data)} conversazioni")

# Prepara dataset per SFT
def format_conversation(item):
    messages = item.get('messages', [])
    text = ""
    for msg in messages:
        role = msg.get('role', '')
        content = msg.get('content', '')
        if role == 'system':
            text += f"<|system|>\n{content}\n"
        elif role == 'user':
            text += f"<|user|>\n{content}\n"
        elif role == 'assistant':
            text += f"<|assistant|>\n{content}\n"
    return {"text": text}

formatted_data = [format_conversation(item) for item in data]
dataset = Dataset.from_list(formatted_data)

# Configura LoRA
print("\n🔧 Configurazione LoRA...")
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

# Training arguments ottimizzati per DGX Spark
print("\n⚙️  Configurazione training...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_steps=50,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    fp16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="none",
    remove_unused_columns=False
)

print("\n" + "="*60)
print("🚀 Avvio training Quigley LoRA su DGX Spark!")
print("="*60)
print(f"📊 Dataset: {len(data)} esempi")
print(f"📁 Output: {OUTPUT_DIR}")
print(f"🎯 Epoche: 3")
print("="*60 + "\n")

print("⚠️  Nota: Xortron è in formato GGUF.")
print("   Per il training serve il formato Transformers (safetensors).")
print("   Puoi:")
print("   1. Convertire GGUF → Transformers con llama.cpp/convert.py")
print("   2. Usare ungguf-to-transformers (non sempre disponibile)")
print("   3. Trainare su una base Mistral 7B e poi merge con Xortron\n")
