#!/usr/bin/env python3
"""
Training LoRA per Quigley su Mistral 7B - Docker Container (Fixed)
"""
import os
import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

# ==================== CONFIGURAZIONE ====================
BASE_MODEL = "/workspace/quigley/models/mistral_7b"
OUTPUT_DIR = "/workspace/quigley/models/quigley_lora_v2"
DATASET_PATH = "/workspace/quigley/data/quigley_combined_dataset.jsonl"

# LoRA Config
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# Training Config
EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 2048
WARMUP_STEPS = 50
SAVE_STEPS = 100
LOGGING_STEPS = 10

# ==================== VERIFICA GPU ====================
print("=" * 60)
print("🚀 QUIGLEY LoRA TRAINING - Docker NGC")
print("=" * 60)
print(f"🖥️  PyTorch: {torch.__version__}")
print(f"📀 CUDA: {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠️  ATTENZIONE: CUDA non disponibile!")
print("=" * 60)

# Verifica modello
if not Path(BASE_MODEL).exists():
    print(f"❌ Modello non trovato: {BASE_MODEL}")
    exit(1)

print(f"✅ Modello base: {BASE_MODEL}")

# Verifica dataset
if not Path(DATASET_PATH).exists():
    print(f"❌ Dataset non trovato: {DATASET_PATH}")
    exit(1)

# ==================== CARICA DATASET ====================
print("\n📚 Caricamento dataset...")
with open(DATASET_PATH) as f:
    data = [json.loads(line) for line in f]
print(f"   ✓ Caricate {len(data)} conversazioni")

# Formatta per SFT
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
            text += f"<|assistant|>\n{content}\n<|end|>\n"
    return {"text": text}

formatted_data = [format_conversation(item) for item in data]
dataset = Dataset.from_list(formatted_data)

# Split train/val
dataset = dataset.shuffle(seed=42)
train_size = int(0.95 * len(dataset))
train_dataset = dataset.select(range(train_size))
eval_dataset = dataset.select(range(train_size, len(dataset)))
print(f"   ✓ Train: {len(train_dataset)} | Val: {len(eval_dataset)}")

# ==================== CARICA MODELLO ====================
print("\n🏗️  Caricamento modello...")
print("   (Questo potrebbe richiedere alcuni minuti...)")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.config.use_cache = False

print(f"   ✓ Modello caricato: {model.config.model_type}")
print(f"   ✓ Parametri: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

# ==================== CONFIGURA LORA ====================
print("\n🔧 Configurazione LoRA...")
lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==================== TRAINING ====================
print("\n⚙️  Configurazione training...")

# Usa SFTConfig invece di TrainingArguments per SFTTrainer
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    warmup_steps=WARMUP_STEPS,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=SAVE_STEPS,
    fp16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="none",
    remove_unused_columns=False,
    load_best_model_at_end=True,
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_text_field="text"
)

print(f"   ✓ Epoche: {EPOCHS}")
print(f"   ✓ Batch size effettivo: {BATCH_SIZE * GRAD_ACCUM}")
print(f"   ✓ Learning rate: {LEARNING_RATE}")
print(f"   ✓ Max sequence length: {MAX_SEQ_LENGTH}")

# Trainer
print("\n" + "=" * 60)
print("🚀 AVVIO TRAINING!")
print("=" * 60)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=sft_config,
)

# Train
trainer.train()

# Salva
print("\n💾 Salvataggio modello...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Modello salvato in: {OUTPUT_DIR}")

# Info finali
print("\n" + "=" * 60)
print("🎉 TRAINING COMPLETATO!")
print("=" * 60)
print(f"📁 Output: {OUTPUT_DIR}")
print(f"📊 LoRA adapter salvato")
