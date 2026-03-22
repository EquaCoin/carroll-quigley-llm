#!/bin/bash
# 🔧 Aggiorna PyTorch per NVIDIA GB10 (Blackwell / sm_121)
# PyTorch 2.7+ supporta ufficialmente sm_120 (compatibile con sm_121)

set -e

echo "═══════════════════════════════════════════════════════════════"
echo "  🔧 Aggiornamento PyTorch per Blackwell (GB10 / sm_121)"
echo "═══════════════════════════════════════════════════════════════"
echo ""

VENV_PATH="/home/aintel/quigley_training/venv"

if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "❌ ERRORE: Virtual environment non trovato"
    exit 1
fi

source "$VENV_PATH/bin/activate"

echo "📦 Versione attuale:"
python3 -c "import torch; print(f'   PyTorch: {torch.__version__}'); print(f'   Arch list: {torch.cuda.get_arch_list()}')" 2>/dev/null || echo "   (non disponibile)"
echo ""

echo "⬇️  Installazione PyTorch 2.7+ per CUDA 12.8 (supporto sm_120/sm_121)..."
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo ""
echo "✅ PyTorch aggiornato!"
echo ""

# Verifica
python3 -c "
import torch
print(f'   PyTorch: {torch.__version__}')
print(f'   CUDA: {torch.version.cuda}')
print(f'   Arch list: {torch.cuda.get_arch_list()}')

if torch.cuda.is_available():
    print(f'   GPU: {torch.cuda.get_device_name(0)}')
    print(f'   Capability: {torch.cuda.get_device_capability()}')
    
    # Test operazioni
    x = torch.randn(100, 100).cuda()
    y = x @ x.T
    print('   ✅ Test CUDA ops: OK')
    
    if 'sm_120' in torch.cuda.get_arch_list() or 'sm_121' in torch.cuda.get_arch_list():
        print('   ✅ Supporto sm_120/sm_121: OK')
    else:
        print('   ⚠️  sm_120 non in arch_list, ma potrebbe funzionare in compatibilità')
"

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "✅ Aggiornamento completato!"
echo "═══════════════════════════════════════════════════════════════"
