#!/usr/bin/env python3
"""Testa la compatibilità dell'ambiente per il training Quigley"""

import os
os.environ["TRANSFORMERS_NO_APEX"] = "1"

import sys

print("="*70)
print("🔍 TEST COMPATIBILITÀ AMBIENTE - Quigley Training")
print("="*70)
print()

# Test 1: PyTorch
print("1️⃣  PyTorch")
try:
    import torch
    print(f"   ✅ Versione: {torch.__version__}")
    print(f"   ✅ CUDA disponibile: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   ✅ Device: {torch.cuda.get_device_name(0)}")
        print(f"   ✅ CUDA version: {torch.version.cuda}")
        # Test compatibility
        try:
            x = torch.randn(10, 10).cuda()
            y = x @ x.T
            print(f"   ✅ Test CUDA ops: OK")
        except Exception as e:
            print(f"   ❌ Test CUDA ops FALLITO: {e}")
            print("   ⚠️  PyTorch non è compatibile con questa GPU!")
            sys.exit(1)
except Exception as e:
    print(f"   ❌ ERRORE: {e}")
    sys.exit(1)

print()

# Test 2: Transformers
print("2️⃣  Transformers")
try:
    import transformers
    print(f"   ✅ Versione: {transformers.__version__}")
    # Check apex
    try:
        from transformers.trainer import is_apex_available
        print(f"   ℹ️  Apex disponibile: {is_apex_available()}")
    except:
        print("   ℹ️  Apex check: disabilitato")
except Exception as e:
    print(f"   ❌ ERRORE: {e}")
    sys.exit(1)

print()

# Test 3: PEFT
print("3️⃣  PEFT")
try:
    import peft
    print(f"   ✅ Versione: {peft.__version__}")
except Exception as e:
    print(f"   ❌ ERRORE: {e}")
    sys.exit(1)

print()

# Test 4: TRL
print("4️⃣  TRL")
try:
    import trl
    print(f"   ✅ Versione: {trl.__version__}")
    from trl import SFTTrainer
    print("   ✅ SFTTrainer importabile")
except Exception as e:
    print(f"   ❌ ERRORE: {e}")
    sys.exit(1)

print()

# Test 5: Datasets
print("5️⃣  Datasets")
try:
    import datasets
    print(f"   ✅ Versione: {datasets.__version__}")
except Exception as e:
    print(f"   ❌ ERRORE: {e}")
    sys.exit(1)

print()
print("="*70)
print("🎉 TUTTI I TEST PASSATI! L'ambiente è pronto per il training.")
print("="*70)
