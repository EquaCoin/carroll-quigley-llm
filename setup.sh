#!/bin/bash
# Setup ambiente per Carroll Quigley Training

set -e

echo "========================================"
echo "🎓 Setup Carroll Quigley Training"
echo "========================================"

# Directory base
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Crea virtual environment
echo -e "\n📦 Creazione virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip -q

# Installa dipendenze
echo -e "\n📚 Installazione dipendenze..."

# Detect architettura
ARCH=$(uname -m)
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    echo "   🔧 Rilevato ARM64 (DGX Spark) - Installo PyTorch per CUDA 12.6"
    pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
else
    echo "   💻 Architettura x86_64"
    pip install -q torch
fi

# Disabilita apex per evitare conflitti con transformers
export TRANSFORMERS_NO_APEX=1

# Installa altre dipendenze
pip install -q \
    transformers \
    accelerate \
    peft \
    trl \
    bitsandbytes \
    datasets

# Per RAG
pip install -q \
    sentence-transformers \
    faiss-cpu

# Per PDF processing
pip install -q \
    pypdf \
    pdfplumber

# Utility
pip install -q \
    numpy \
    tqdm \
    colorama

echo -e "\n✅ Setup completato!"
echo -e "\nPer attivare l'ambiente:"
echo "  source venv/bin/activate"
echo -e "\nPer preparare il dataset:"
echo "  python3 scripts/prepare_quigley_dataset.py"
echo -e "\nPer creare l'indice RAG:"
echo "  python3 scripts/setup_rag.py"
echo -e "\nPer il training LoRA (richiede ~20GB VRAM/RAM):"
echo "  python3 scripts/train_quigley_lora.py --model Qwen/Qwen2.5-7B-Instruct --epochs 3"
echo -e "\nPer chattare con il modello:"
echo "  python3 scripts/quigley_chat.py --model Qwen/Qwen2.5-7B-Instruct --lora models/quigley_lora/lora_adapter --rag"
