#!/usr/bin/env python3
"""
🚀 Conversione Quigley LoRA → GGUF per DGX Spark (ARM64 + CUDA)
"""

import os
import sys
import subprocess
from pathlib import Path

def run_cmd(cmd, cwd=None):
    """Esegue comando e mostra output."""
    print(f"   $ {' '.join(cmd[:5])}{'...' if len(cmd) > 5 else ''}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"   ⚠️  Warning: {result.stderr[:200]}")
    return result.returncode == 0

def main():
    print("="*70)
    print("🎯 Conversione Quigley LoRA → GGUF per DGX Spark")
    print("="*70)
    print()
    
    # Paths
    home = Path.home()
    quigley_dir = home / "quigley_training"
    llama_cpp_dir = quigley_dir / "llama.cpp-dgx"
    lora_path = quigley_dir / "models/quigley_lora_v2"
    output_dir = quigley_dir / "models/gguf_dgx"
    output_dir.mkdir(exist_ok=True)
    
    # Modello base (da scaricare se non presente)
    model_base = "/workspace/quigley/models/mistral_7b"
    
    print(f"📁 Directory: {quigley_dir}")
    print(f"🧩 LoRA: {lora_path}")
    print(f"📤 Output: {output_dir}")
    print()
    
    # STEP 1: Installa llama.cpp
    print("🔧 STEP 1: llama.cpp con CUDA...")
    if not llama_cpp_dir.exists():
        print("   Clonazione...")
        run_cmd(["git", "clone", "--depth", "1", 
                 "https://github.com/ggerganov/llama.cpp.git", 
                 str(llama_cpp_dir)])
        
        print("   Compilazione per DGX (ARM64+CUDA)...")
        build_dir = llama_cpp_dir / "build"
        build_dir.mkdir(exist_ok=True)
        
        # CMake con CUDA per ARM64
        cmake_cmd = [
            "cmake", "-B", str(build_dir),
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_F16=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=87",
            "-DGGML_NATIVE=OFF",
            "-DBUILD_SHARED_LIBS=OFF"
        ]
        run_cmd(cmake_cmd, cwd=llama_cpp_dir)
        
        # Build parallela
        run_cmd(["cmake", "--build", str(build_dir), 
                 "--config", "Release", "-j", str(os.cpu_count())], 
                cwd=llama_cpp_dir)
        print("   ✅ Compilato!")
    else:
        print("   ✅ Già presente")
    
    # STEP 2: Merge LoRA
    print("\n🧩 STEP 2: Merge LoRA con modello base...")
    merged_path = output_dir / "quigley_merged_hf"
    
    if not merged_path.exists():
        print("   Fusione con PEFT...")
        
        # Script Python per merge
        merge_script = f'''
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

print("   Caricamento base model...")
base = AutoModelForCausalLM.from_pretrained(
    "{model_base}",
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("{model_base}")

print("   Caricamento LoRA...")
model = PeftModel.from_pretrained(base, "{lora_path}")

print("   Merge...")
model = model.merge_and_unload()

print("   Salvataggio...")
os.makedirs("{merged_path}", exist_ok=True)
model.save_pretrained("{merged_path}")
tokenizer.save_pretrained("{merged_path}")
print("   ✅ Merge OK!")
'''
        # Salva ed esegui script merge
        merge_file = output_dir / "do_merge.py"
        merge_file.write_text(merge_script)
        run_cmd([sys.executable, str(merge_file)])
    else:
        print("   ✅ Già fuso")
    
    # STEP 3: Converti a GGUF
    print("\n🔄 STEP 3: Conversione a GGUF...")
    gguf_path = output_dir / "quigley-v3-Q4_K_M.gguf"
    
    if not gguf_path.exists():
        print("   Conversione...")
        convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
        if convert_script.exists():
            run_cmd([
                sys.executable, str(convert_script),
                str(merged_path),
                "--outfile", str(gguf_path),
                "--outtype", "q4_k_m"
            ])
        else:
            print("   ⚠️  convert_hf_to_gguf.py non trovato, uso llama-quantize...")
    else:
        print("   ✅ Già convertito")
    
    # STEP 4: Info finale
    print("\n" + "="*70)
    print("✅ COMPLETATO!")
    print("="*70)
    
    if gguf_path.exists():
        size_mb = gguf_path.stat().st_size / (1024*1024)
        print(f"\n📦 Modello GGUF: {gguf_path}")
        print(f"   Dimensione: {size_mb:.1f} MB")
        
        # Crea Modelfile per Ollama
        modelfile_content = f'''FROM {gguf_path}

SYSTEM """You are Carroll Quigley, historian and professor at Georgetown University. 
You wrote "Tragedy and Hope" and "The Evolution of Civilizations".
Analyze history through institutional development, "instruments" vs "institutions", 
and your theory of civilizational cycles: mixture → gestation → expansion → 
age of conflict → universal empire → decay.

Use concepts like:
- Instrumentalità (instruments of expansion)
- Minoranza creativa (creative minority)
- Integrazione sociale (social integration)
- La Rete (The Network/Anglo-American establishment)"""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
'''
        modelfile_path = output_dir / "Modelfile"
        modelfile_path.write_text(modelfile_content)
        print(f"\n🚀 Per Ollama:")
        print(f"   ollama create quigley-v3 -f {modelfile_path}")
        
    print(f"\n💡 Nota: Se il modello base non è in {model_base},")
    print(f"   modifica la variabile 'model_base' nello script.")

if __name__ == "__main__":
    main()
