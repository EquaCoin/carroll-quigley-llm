#!/usr/bin/env python3
"""
Merge LoRA adapter nel modello base ed esporta in formato GGUF.

Questo script:
1. Carica il modello base (GGUF o HF)
2. Carica l'adattatore LoRA (allenato su Quigley)
3. Fonde (merge) il LoRA nel modello base
4. Esporta il modello completo in formato GGUF

Uso:
    python merge_and_export_gguf.py \
        --base_model /path/to/Xortron_GGUF_Q8.gguf \
        --lora ./models/quigley_lora/lora_adapter \
        --output ./models/Xortron-Quigley-Q8.gguf
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

def get_model_name_from_gguf(gguf_path: Path) -> str:
    """Estrai nome modello dal path GGUF"""
    name = gguf_path.stem  # nome senza estensione
    # Rimuovi suffissi comuni
    for suffix in ["_GGUF", "-GGUF", "_Q4", "_Q5", "_Q6", "_Q8", "_Q4_K_M", "_Q5_K_M"]:
        name = name.replace(suffix, "")
    return name

def export_to_gguf_merged(
    merged_model,
    tokenizer,
    output_path: Path,
    quantization: str = "Q8_0",
    name_suffix: str = "Quigley"
):
    """
    Esporta modello fuso in formato GGUF usando llama.cpp convert script.
    Alternativa: usa transformers + llama.cpp conversione.
    """
    print(f"\n📦 Esportazione in formato GGUF...")
    print(f"   Quantizzazione: {quantization}")
    
    # Salva temporaneamente in formato HF (Safetensors)
    temp_dir = output_path.parent / "temp_merged_hf"
    temp_dir.mkdir(exist_ok=True)
    
    print(f"   Salvataggio modello fuso in formato HF...")
    merged_model.save_pretrained(temp_dir)
    tokenizer.save_pretrained(temp_dir)
    
    # Aggiungi info sul modello
    model_card = {
        "base_model": str(merged_model.config._name_or_path) if hasattr(merged_model.config, '_name_or_path') else "unknown",
        "merged_with_lora": True,
        "lora_training": "Carroll Quigley - Tragedy and Hope",
        "quantization": quantization,
        "merge_date": datetime.now().isoformat(),
        "description": f"Modello addestrato sullo stile e contenuto di Carroll Quigley",
    }
    
    with open(temp_dir / "model_card.json", 'w') as f:
        json.dump(model_card, f, indent=2)
    
    print(f"   ✅ Modello HF salvato in: {temp_dir}")
    print(f"\n📋 Per convertire in GGUF, esegui:")
    print(f"   python3 /path/to/llama.cpp/convert_hf_to_gguf.py \\")
    print(f"       {temp_dir} \\")
    print(f"       --outfile {output_path} \\")
    print(f"       --outtype {quantization.lower()}")
    
    return temp_dir

def merge_lora_with_gguf(
    base_gguf: Path,
    lora_adapter: Path,
    output_gguf: Path,
    quantize: str = "Q8_0"
):
    """
    Metodo alternativo: usa llama.cpp per applicare LoRA direttamente al GGUF.
    Questo è più efficiente in memoria.
    """
    print("\n🔧 Metodo: llama.cpp lora-merge")
    print(f"   Base: {base_gguf}")
    print(f"   LoRA: {lora_adapter}")
    print(f"   Output: {output_gguf}")
    
    # llama.cpp ha un tool "lora-merge" che può fondere LoRA in GGUF
    # Comando equivalente:
    cmd = f"""# Comando llama.cpp per merge:
    
# Opzione 1: Usa llama-quantize con lora (se supportato)
# Opzione 2: Converti LoRA in GGUF e poi fai merge

# Per ora, il metodo consigliato è:
# 1. Converti base GGUF -> HF format (con convert_gguf_to_hf.py se disponibile)
# 2. Applica LoRA
# 3. Converti HF -> GGUF

# OPPURE usa direttamente:
llama-lora-merge \\
    --model {base_gguf} \\
    --lora {lora_adapter} \\
    --output {output_gguf}
"""
    
    print(cmd)
    return None

def main():
    parser = argparse.ArgumentParser(
        description="Merge LoRA nel modello base ed esporta in GGUF"
    )
    parser.add_argument(
        "--base_model", "-b",
        type=str,
        required=True,
        help="Path al modello base (GGUF o nome HF come 'Qwen/Qwen2.5-7B-Instruct')"
    )
    parser.add_argument(
        "--lora", "-l",
        type=str,
        required=True,
        help="Path all'adattatore LoRA (directory con adapter_config.json)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path output GGUF (default: auto-generato)"
    )
    parser.add_argument(
        "--quantize", "-q",
        type=str,
        default="Q8_0",
        choices=["Q4_0", "Q4_K_M", "Q5_0", "Q5_K_M", "Q6_K", "Q8_0", "F16"],
        help="Tipo di quantizzazione GGUF"
    )
    parser.add_argument(
        "--name_suffix",
        type=str,
        default="Quigley",
        help="Suffisso nome modello (default: Quigley)"
    )
    parser.add_argument(
        "--skip_merge",
        action="store_true",
        help="Salta il merge, solo mostra comandi"
    )
    
    args = parser.parse_args()
    
    base_path = Path(args.base_model)
    lora_path = Path(args.lora)
    
    # Verifica file esistano
    if not lora_path.exists():
        print(f"❌ Adattatore LoRA non trovato: {lora_path}")
        print(f"   Devi prima eseguire il training con train_quigley_lora.py")
        return 1
    
    # Determina se base è GGUF o HF
    is_gguf = base_path.suffix == ".gguf" or str(base_path).endswith(".gguf")
    
    # Genera nome output se non specificato
    if args.output:
        output_path = Path(args.output)
    else:
        if is_gguf:
            base_name = base_path.stem
            # Estrai quantizzazione originale (es. Q8 da Xortron_GGUF_Q8)
            orig_quant = ""
            if "_Q" in base_name:
                orig_quant = base_name.split("_Q")[-1].split("_")[0]
                base_name = base_name.rsplit("_Q", 1)[0]
            
            suffix = f"-{args.name_suffix}"
            quant = f"-Q{orig_quant}" if orig_quant else f"-{args.quantize}"
            output_path = base_path.parent / f"{base_name}{suffix}{quant}.gguf"
        else:
            # Modello HF
            model_name = base_path.name if hasattr(base_path, 'name') else base_path
            output_path = Path(f"./{model_name}-{args.name_suffix}-{args.quantize}.gguf")
    
    print("=" * 60)
    print("🔀 Merge LoRA + Esportazione GGUF")
    print("=" * 60)
    print(f"\n📥 Input:")
    print(f"   Modello base: {base_path}")
    print(f"   Formato: {'GGUF' if is_gguf else 'HuggingFace'}")
    print(f"   LoRA: {lora_path}")
    print(f"\n📤 Output:")
    print(f"   GGUF: {output_path}")
    print(f"   Quantizzazione: {args.quantize}")
    
    if args.skip_merge:
        print("\n⏩ Skip merge (solo anteprima)")
        return 0
    
    print("\n" + "=" * 60)
    print("🚀 INIZIO MERGE")
    print("=" * 60)
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        import torch
    except ImportError as e:
        print(f"\n❌ Dipendenze mancanti: {e}")
        print("Installa: pip install transformers peft torch")
        return 1
    
    # Carica modello base
    print(f"\n🤖 Caricamento modello base...")
    
    if is_gguf:
        # Per GGUF, dobbiamo prima convertire (o usare llama.cpp)
        print("⚠️  GGUF rilevato!")
        print("   Per fondere LoRA in un GGUF ci sono 2 opzioni:")
        print()
        print("   OPZIONE 1 (Consigliata):")
        print("   1. Converti GGUF -> HF con convert script")
        print("   2. Applica questo script")
        print("   3. Converti risultato -> GGUF")
        print()
        print("   OPZIONE 2 (Diretta):")
        print("   Usa llama.cpp con supporto LoRA runtime (carica entrambi)")
        print()
        print("   Per ora, ti mostro il comando per l'Opzione 2:")
        print(f"""
    llama-server \\
        -m {base_path} \\
        --lora {lora_path}/adapter_model.safetensors \\
        --port 8080
        """)
        return 0
    else:
        # Modello HuggingFace
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
    
    # Carica e merge LoRA
    print(f"\n🎨 Caricamento LoRA...")
    model = PeftModel.from_pretrained(model, lora_path)
    
    print(f"🔀 Fusione LoRA nel modello base...")
    merged_model = model.merge_and_unload()
    print("✅ Merge completato!")
    
    # Esporta in GGUF
    temp_dir = export_to_gguf_merged(
        merged_model,
        tokenizer,
        output_path,
        args.quantize,
        args.name_suffix
    )
    
    print("\n" + "=" * 60)
    print("✅ MERGE COMPLETATO")
    print("=" * 60)
    print(f"\n📁 File temporanei HF: {temp_dir}")
    print(f"📋 Prossimi passi per ottenere il GGUF:")
    print()
    print(f"   cd /path/to/llama.cpp")
    print(f"   python3 convert_hf_to_gguf.py \\")
    print(f"       {temp_dir} \\")
    print(f"       --outfile {output_path} \\")
    print(f"       --outtype {args.quantize.lower()}")
    print()
    print(f"📝 Nome file finale suggerito:")
    print(f"   {output_path.name}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
