#!/bin/bash
#
# Post-Training Script: Integrazione Quigley LoRA con Xortron
#

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

CONTAINER_NAME="quigley_train"
LORA_PATH="/workspace/quigley/models/quigley_lora_v2"
XORTRON_GGUF="/workspace/quigley/models/xortron_quigley.gguf"

show_menu() {
    echo "=============================================="
    echo "   POST-TRAINING: QUIGLEY + XORTRON"
    echo "=============================================="
    echo ""
    echo "Scegli l'opzione di integrazione:"
    echo ""
    echo "  1) Converti LoRA per llama.cpp + Xortron"
    echo "     (usa Xortron GGUF + LoRA Quigley separati)"
    echo ""
    echo "  2) Mergia LoRA con Mistral 7B (default)"
    echo "     (modello standalone Quigley)"
    echo ""
    echo "  3) Mergia LoRA con Xortron (se disponibile HF)"
    echo "     (richiede Xortron in formato HF)"
    echo ""
    echo "  4) Crea Modelfile per Ollama (Xortron + Quigley)"
    echo ""
    read -p "Scelta (1-4): " choice
    
    case $choice in
        1) convert_lora_for_llamacpp ;;
        2) merge_with_mistral ;;
        3) merge_with_xortron ;;
        4) create_ollama_modelfile ;;
        *) log_error "Scelta non valida"; exit 1 ;;
    esac
}

convert_lora_for_llamacpp() {
    log_info "Conversione LoRA per llama.cpp..."
    
    cat > /tmp/convert_lora_gguf.py << 'PYEOF'
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
import sys

# Carica modello base (serve per estrarre il LoRA)
base_path = "/workspace/quigley/models/mistral_7b"
lora_path = "/workspace/quigley/models/quigley_lora_v2"
output_path = "/workspace/quigley/models/quigley_lora_v2.gguf"

print("Caricamento modello base...")
model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True
)

print("Caricamento LoRA...")
model = PeftModel.from_pretrained(model, lora_path)

print("Estrazione pesi LoRA...")
# Salva solo l'adapter in formato HF per conversione GGUF
model.save_pretrained("/workspace/quigley/models/quigley_lora_hf")

print(f"LoRA esportato in: /workspace/quigley/models/quigley_lora_hf")
print("Per usarlo con llama.cpp + Xortron:")
print("  ./llama-cli -m Xortron_GGUF_Q8.gguf --lora quigley_lora_v2.gguf -p \"Prompt\"")
PYEOF

    docker cp /tmp/convert_lora_gguf.py "$CONTAINER_NAME":/workspace/quigley/convert_lora_gguf.py
    docker exec "$CONTAINER_NAME" python /workspace/quigley/convert_lora_gguf.py
    
    log_success "LoRA convertito!"
    
    # Crea script di avvio
    cat > quigley_training/run_xortron_quigley.sh << 'EOF'
#!/bin/bash
# Avvia Xortron + LoRA Quigley con llama.cpp

XORTRON_MODEL="$HOME/llama.cpp/models/Xortron_GGUF_Q8.gguf"
QUIGLEY_LORA="$HOME/quigley_training/models/quigley_lora_hf"
LLAMA_CPP="$HOME/llama.cpp"

if [ ! -f "$XORTRON_MODEL" ]; then
    echo "Errore: Xortron non trovato in $XORTRON_MODEL"
    exit 1
fi

cd "$LLAMA_CPP"

./llama-cli \
    -m "$XORTRON_MODEL" \
    --lora "$QUIGLEY_LORA" \
    -p "You are Carroll Quigley, historian and professor. User: What are the instruments of expansion? Assistant:" \
    -n 512 \
    --temp 0.7 \
    --top-p 0.9 \
    --top-k 40
EOF
    chmod +x quigley_training/run_xortron_quigley.sh
    
    log_success "Script run_xortron_quigley.sh creato!"
}

merge_with_mistral() {
    log_info "Merge LoRA con Mistral 7B..."
    
    cat > /tmp/merge_mistral.py << 'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_path = "/workspace/quigley/models/mistral_7b"
lora_path = "/workspace/quigley/models/quigley_lora_v2"
output_path = "/workspace/quigley/models/quigley_mistral_merged"

print("Caricamento Mistral 7B...")
model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

print("Applicazione LoRA Quigley...")
model = PeftModel.from_pretrained(model, lora_path)

print("Merge...")
model = model.merge_and_unload()

print("Salvataggio...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print(f"Modello salvato in: {output_path}")
PYEOF

    docker cp /tmp/merge_mistral.py "$CONTAINER_NAME":/workspace/quigley/merge_mistral.py
    docker exec "$CONTAINER_NAME" python /workspace/quigley/merge_mistral.py
    
    log_success "Merge completato!"
}

merge_with_xortron() {
    log_warn "Questa opzione richiede Xortron in formato HuggingFace"
    log_info "Verifico disponibilità..."
    
    if docker exec "$CONTAINER_NAME" test -d "/workspace/quigley/models/xortron_hf" 2>/dev/null; then
        log_info "Xortron HF trovato, procedo con merge..."
        
        cat > /tmp/merge_xortron.py << 'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_path = "/workspace/quigley/models/xortron_hf"
lora_path = "/workspace/quigley/models/quigley_lora_v2"
output_path = "/workspace/quigley/models/xortron_quigley_merged"

print("Caricamento Xortron...")
model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

print("Applicazione LoRA Quigley...")
model = PeftModel.from_pretrained(model, lora_path)

print("Merge...")
model = model.merge_and_unload()

print("Salvataggio...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print(f"Modello Xortron+Quigley salvato in: {output_path}")
PYEOF

        docker cp /tmp/merge_xortron.py "$CONTAINER_NAME":/workspace/quigley/merge_xortron.py
        docker exec "$CONTAINER_NAME" python /workspace/quigley/merge_xortron.py
        log_success "Merge Xortron+Quigley completato!"
    else
        log_warn "Xortron HF non trovato in /workspace/quigley/models/xortron_hf"
        log_info "Puoi convertire Xortron GGUF in HF con:"
        log_info "  python convert_llama_gguf_to_hf.py Xortron_GGUF_Q8.gguf"
        log_info ""
        log_info "Procedo con opzione 1 (LoRA separato per llama.cpp)"
        convert_lora_for_llamacpp
    fi
}

create_ollama_modelfile() {
    log_info "Creazione Modelfile per Ollama..."
    
    # Copia Xortron nel container se necessario
    if ! docker exec "$CONTAINER_NAME" test -f "/workspace/quigley/models/Xortron_GGUF_Q8.gguf" 2>/dev/null; then
        log_info "Copia Xortron nel container..."
        docker cp /home/aintel/llama.cpp/models/Xortron_GGUF_Q8.gguf "$CONTAINER_NAME":/workspace/quigley/models/
    fi
    
    cat > quigley_training/Modelfile.xortron << 'EOF'
FROM ./models/Xortron_GGUF_Q8.gguf

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 4096

SYSTEM """You are an AI assistant powered by Xortron with specialized knowledge from Carroll Quigley's works.

Your knowledge includes:
- "Tragedy and Hope: A History of the World in Our Time" (1966)
- "The Evolution of Civilizations" (1961/1979)
- "The Anglo-American Establishment" (1981)
- "Weapons Systems and Political Stability" (1983)

When discussing history, civilization cycles, institutional analysis, or 20th century geopolitics, draw upon Quigley's analytical framework and insights.

Respond with scholarly depth and historical precision."""
EOF

    log_success "Modelfile.xortron creato!"
    log_info "Per usarlo con Ollama:"
    log_info "  cd quigley_training"
    log_info "  ollama create xortron-quigley -f Modelfile.xortron"
    log_info "  ollama run xortron-quigley"
}

check_training() {
    log_info "Verifico training..."
    
    if ! docker ps | grep -q "$CONTAINER_NAME"; then
        log_error "Container non trovato!"
        exit 1
    fi
    
    if docker exec "$CONTAINER_NAME" pgrep -f "train_docker" > /dev/null; then
        log_warn "Training ancora in corso!"
        read -p "Attendere completamento? (Y/n): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Nn]$ ]]; then
            exit 0
        fi
        
        while docker exec "$CONTAINER_NAME" pgrep -f "train_docker" > /dev/null; do
            sleep 30
            PROGRESS=$(docker exec "$CONTAINER_NAME" grep -oE "[0-9]+%.*[0-9]+/540" /workspace/quigley/training_blackwell.log 2>/dev/null | tail -1 || echo "N/A")
            echo -ne "\r⏳ Progresso: $PROGRESS    "
        done
        echo ""
        log_success "Training completato!"
    fi
    
    if docker exec "$CONTAINER_NAME" test -f "${LORA_PATH}/adapter_model.safetensors" 2>/dev/null || \
       docker exec "$CONTAINER_NAME" test -f "${LORA_PATH}/adapter_model.bin" 2>/dev/null; then
        log_success "LoRA adapter pronto!"
    else
        log_error "LoRA adapter non trovato!"
        exit 1
    fi
}

main() {
    check_training
    show_menu
    
    echo ""
    echo "=============================================="
    echo "   POST-TRAINING COMPLETATO!"
    echo "=============================================="
}

trap 'echo; log_warn "Interrotto"; exit 130' INT

main "$@"
