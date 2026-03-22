#!/bin/bash
#
# Post-Training Script: Merge LoRA + Test Modello Quigley
# Autocompletamento del training e deployment
#

set -e

# Colori
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Configurazione
CONTAINER_NAME="quigley_train"
LORA_PATH="/workspace/quigley/models/quigley_lora_v2"
BASE_MODEL="/workspace/quigley/models/mistral_7b"
MERGED_OUTPUT="/workspace/quigley/models/quigley_merged_v2"
GGUF_OUTPUT="/workspace/quigley/models/quigley_v2.gguf"

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_training_complete() {
    log_info "Verifico stato training..."
    
    if ! docker ps | grep -q "$CONTAINER_NAME"; then
        log_error "Container $CONTAINER_NAME non trovato!"
        exit 1
    fi
    
    if docker exec "$CONTAINER_NAME" test -f "${LORA_PATH}/adapter_model.safetensors" 2>/dev/null || \
       docker exec "$CONTAINER_NAME" test -f "${LORA_PATH}/adapter_model.bin" 2>/dev/null; then
        log_success "LoRA adapter trovato!"
    else
        log_warn "LoRA adapter non trovato, verifico training in corso..."
        
        if docker exec "$CONTAINER_NAME" pgrep -f "train_docker" > /dev/null; then
            log_info "Training ancora in corso. Attendo completamento..."
            echo "Premi CTRL+C per uscire e riavviare manualmente piu tardi"
            echo "Oppure attendi il completamento automatico..."
            
            while docker exec "$CONTAINER_NAME" pgrep -f "train_docker" > /dev/null; do
                sleep 30
                PROGRESS=$(docker exec "$CONTAINER_NAME" grep -oE "[0-9]+%.*[0-9]+/540" /workspace/quigley/training_blackwell.log 2>/dev/null | tail -1 || echo "N/A")
                echo -ne "\r⏳ Progresso: $PROGRESS    "
            done
            echo ""
            log_success "Training completato!"
        else
            log_error "Training non trovato e nessun adapter salvato!"
            exit 1
        fi
    fi
}

merge_model() {
    log_info "Avvio merge LoRA con modello base..."
    
    cat > /tmp/merge_script.py << 'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_path = "/workspace/quigley/models/mistral_7b"
lora_path = "/workspace/quigley/models/quigley_lora_v2"
output_path = "/workspace/quigley/models/quigley_merged_v2"

print("Caricamento modello base...")
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

print("Caricamento LoRA adapter...")
model = PeftModel.from_pretrained(model, lora_path)

print("Merge in corso...")
model = model.merge_and_unload()

print("Salvataggio modello mergiato...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print(f"Modello mergiato salvato in: {output_path}")
PYEOF

    docker cp /tmp/merge_script.py "$CONTAINER_NAME":/workspace/quigley/merge_script.py
    docker exec "$CONTAINER_NAME" python /workspace/quigley/merge_script.py
    
    log_success "Merge completato!"
}

test_model() {
    log_info "Esecuzione test modello..."
    
    cat > /tmp/test_model.py << 'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/workspace/quigley/models/quigley_merged_v2"

print("Test caricamento modello...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

print("Test generazione...")
prompt = """<|system|>
You are Carroll Quigley, the renowned historian and professor.

<|user|>
What are the main instruments of expansion in a civilization according to your theory?

<|assistant|>"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\n" + "="*60)
print("RISPOSTA DEL MODELLO:")
print("="*60)
print(response[len(prompt):])
print("="*60)

with open("/workspace/quigley/test_output.txt", "w") as f:
    f.write(response)

print("\nTest completato! Output salvato in: /workspace/quigley/test_output.txt")
PYEOF

    docker cp /tmp/test_model.py "$CONTAINER_NAME":/workspace/quigley/test_model.py
    docker exec "$CONTAINER_NAME" python /workspace/quigley/test_model.py
    
    log_success "Test completato!"
}

convert_gguf() {
    log_info "Conversione in formato GGUF..."
    
    if [ ! -d "$HOME/llama.cpp" ]; then
        log_warn "llama.cpp non trovato. Clono repository..."
        git clone https://github.com/ggerganov/llama.cpp.git "$HOME/llama.cpp" --depth 1
    fi
    
    CONVERT_SCRIPT="$HOME/llama.cpp/convert_hf_to_gguf.py"
    if [ ! -f "$CONVERT_SCRIPT" ]; then
        CONVERT_SCRIPT="$HOME/llama.cpp/convert.py"
    fi
    
    log_info "Conversione modello in GGUF Q4_K_M..."
    
    python3 "$CONVERT_SCRIPT" \
        "$HOME/quigley_training/models/quigley_merged_v2" \
        --outfile "$HOME/quigley_training/models/quigley_v2.gguf" \
        --outtype q4_k_m 2>&1 | tee /tmp/gguf_conversion.log
    
    if [ $? -eq 0 ]; then
        log_success "Conversione GGUF completata!"
        ls -lh "$HOME/quigley_training/models/quigley_v2.gguf"
    else
        log_warn "Conversione GGUF fallita (non critico)"
    fi
}

show_summary() {
    echo ""
    echo "=============================================="
    echo "     POST-TRAINING COMPLETATO!"
    echo "=============================================="
    echo ""
    echo "File generati:"
    echo "   • LoRA Adapter:     models/quigley_lora_v2/"
    echo "   • Modello Mergiato: models/quigley_merged_v2/"
    
    if [ -f "$HOME/quigley_training/models/quigley_v2.gguf" ]; then
        echo "   • GGUF Q4_K_M:      models/quigley_v2.gguf"
    fi
    
    echo ""
    echo "Test output:"
    docker exec "$CONTAINER_NAME" cat /workspace/quigley/test_output.txt 2>/dev/null || echo "   (vedi test_output.txt)"
    
    echo ""
    echo "Comandi utili:"
    echo "   # Chat interattiva:"
    echo "   docker exec -it $CONTAINER_NAME bash"
    echo "   cd /workspace/quigley && python scripts/quigley_chat.py"
    echo ""
    echo "   # Avvia con Ollama:"
    echo "   ollama create quigley-v2 -f Modelfile"
    echo "   ollama run quigley-v2"
}

main() {
    echo "=============================================="
    echo "     POST-TRAINING PIPELINE - QUIGLEY V2"
    echo "=============================================="
    echo ""
    
    check_training_complete
    merge_model
    test_model
    
    read -p "Convertire in formato GGUF? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        convert_gguf
    fi
    
    show_summary
}

trap 'echo; log_warn "Interrotto"; exit 130' INT

main "$@"
