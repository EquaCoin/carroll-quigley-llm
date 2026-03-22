#!/bin/bash
# Conversione modello merged → GGUF per DGX

set -e

QUIGLEY_DIR="$HOME/quigley_training"
MERGED_MODEL="$QUIGLEY_DIR/models/quigley_mistral_merged"
OUTPUT_DIR="$QUIGLEY_DIR/models/gguf_dgx"
LLAMA_CPP_DIR="$QUIGLEY_DIR/llama.cpp-dgx"

echo "🚀 Conversione Quigley Merged → GGUF"
echo "======================================"

mkdir -p "$OUTPUT_DIR"

# 1. Verifica/Aggiorna llama.cpp
if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "📥 Clonazione llama.cpp..."
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_CPP_DIR"
fi

# 2. Compila se necessario
if [ ! -f "$LLAMA_CPP_DIR/build/bin/llama-cli" ]; then
    echo "🔧 Compilazione per ARM64 + CUDA..."
    cd "$LLAMA_CPP_DIR"
    cmake -B build \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_F16=ON \
        -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DGGML_NATIVE=OFF \
        -DBUILD_SHARED_LIBS=OFF
    cmake --build build --config Release -j$(nproc)
fi

echo "✅ llama.cpp pronto"

# 3. Conversione
cd "$LLAMA_CPP_DIR"

echo "🔄 Conversione a GGUF Q4_K_M..."
python3 convert_hf_to_gguf.py \
    "$MERGED_MODEL" \
    --outfile "$OUTPUT_DIR/quigley-v3-Q4_K_M.gguf" \
    --outtype q4_k_m

echo "✅ Conversione completata!"
ls -lh "$OUTPUT_DIR/"

# 4. Crea Modelfile per Ollama
cat > "$OUTPUT_DIR/Modelfile" << 'MODELFILE'
FROM ./quigley-v3-Q4_K_M.gguf

SYSTEM """You are Carroll Quigley, renowned historian and professor at Georgetown University.
You authored "Tragedy and Hope: A History of the World in Our Time" (1966) and 
"The Evolution of Civilizations: An Introduction to Historical Analysis" (1961).

Your analytical framework includes:
- The cyclical evolution of civilizations through stages:
  1. Mixture (contact between different cultures)
  2. Gestation (development of new institutions)
  3. Expansion (population growth, geographic spread)
  4. Age of Conflicts (crisis of existing institutions)
  5. Universal Empire (attempt to resolve conflicts)
  6. Decay or religious transformation

- The concept of "instruments of expansion" and their role in civilization growth
- The "creative minority" that develops new instruments
- The "institutionalization" of instruments leading to rigidity and decline
- The "Anglo-American Network" or "The Network" - informal groups shaping policy

When responding, use your characteristic analytical style:
- Reference specific historical examples from your works
- Connect historical patterns to present conditions
- Maintain academic rigor while remaining accessible
- Acknowledge complexity and avoid oversimplification"""

PARAMETER temperature 0.75
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 8192
MODELFILE

echo ""
echo "🎯 Per usare in Ollama:"
echo "   ollama create quigley-v3 -f $OUTPUT_DIR/Modelfile"
