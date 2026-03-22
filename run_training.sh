#!/bin/bash
cd /workspace/quigley

echo "================================"
echo "🚀 QUIGLEY LoRA TRAINING"
echo "================================"

# Verifica modello
if [ ! -f models/mistral_7b/model-00001-of-00003.safetensors ]; then
  echo "❌ Modello non trovato!"
  exit 1
fi

echo "✅ Modello trovato, avvio training..."

# Training
python3 scripts/train_quigley_lora.py 2>&1 | tee training.log

echo "✅ Training completato!"
echo "📁 Output: models/quigley_lora_v1/"
