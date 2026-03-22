#!/bin/bash
# 🔧 Aggiorna PyTorch per DGX Spark (ARM64 + NVIDIA GB10)

set -e

echo "═══════════════════════════════════════════════════════════════"
echo "  🔧 Aggiornamento PyTorch per DGX Spark"
echo "  (ARM64 + NVIDIA GB10 - CUDA 12.6)"
echo "═══════════════════════════════════════════════════════════════"
echo ""

VENV_PATH="/home/aintel/quigley_training/venv"

if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "❌ ERRORE: Virtual environment non trovato"
    echo "   Esegui prima: bash setup.sh"
    exit 1
fi

source "$VENV_PATH/bin/activate"

echo "📦 Versione attuale:"
python3 -c "import torch; print(f'   PyTorch: {torch.__version__}')"
echo ""

echo "⬇️  Installazione PyTorch per CUDA 12.6 (compatibile GB10)..."
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

echo ""
echo "✅ PyTorch aggiornato!"
echo ""
python3 -c "import torch; print(f'   Nuova versione: {torch.__version__}')"

# Test
echo ""
echo "🧪 Test compatibilità..."
python3 -c "
import torch
x = torch.randn(100, 100).cuda()
y = x @ x.T
print('   ✅ Test CUDA: OK')
print(f'   ✅ GPU: {torch.cuda.get_device_name(0)}')
"

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "✅ Aggiornamento completato!"
echo "═══════════════════════════════════════════════════════════════"
