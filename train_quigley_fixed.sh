#!/bin/bash
# 🚀 Training Quigley - Script corretto con venv

echo "═══════════════════════════════════════════════════════════════"
echo "  🎓 TRAINING QUIGLEY - Ambiente corretto"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Attiva il venv corretto
VENV_PATH="/home/aintel/quigley_training/venv"

if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "❌ ERRORE: Virtual environment non trovato in $VENV_PATH"
    echo "   Esegui prima: bash setup.sh"
    exit 1
fi

source "$VENV_PATH/bin/activate"

# 🔧 Disabilita apex per evitare conflitti con transformers
export TRANSFORMERS_NO_APEX=1

echo "✅ Ambiente virtuale attivato"
echo "   Python: $(which python3)"
echo "   Versione: $(python3 --version)"
echo ""

# Verifica dipendenze
echo "🔍 Verifica dipendenze..."
python3 -c "
import torch
print(f'   PyTorch: {torch.__version__}')
print(f'   CUDA: {torch.cuda.is_available()}')
import transformers, peft, trl, datasets
print('   ✅ Tutte le librerie OK')
" || {
    echo "❌ Errore nelle dipendenze!"
    exit 1
}

echo ""
echo "🚀 Avvio training..."
echo ""

# Esegui il training
cd /home/aintel/quigley_training
python3 v4_pipeline/train_quigley_v4.py

echo ""
echo "✅ Training completato!"
