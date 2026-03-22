#!/bin/bash
# Quigley Training Manager - Utility per gestire il progetto

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Colori
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║${NC}              QUIGLEY TRAINING MANAGER                      ${BLUE}║${NC}"
    echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

# ==================== COMANDI ====================

cmd_status() {
    echo -e "${YELLOW}📊 STATO PROGETTO${NC}"
    echo ""
    
    # Container
    if docker ps | grep -q quigley_train; then
        echo -e "  ${GREEN}✅${NC} Container: Attivo"
        
        # Download progress
        SIZE=$(docker exec quigley_train du -sh /workspace/quigley/models/mistral_7b/ 2>/dev/null | cut -f1 || echo "N/A")
        echo -e "  ${GREEN}📥${NC} Download: $SIZE / ~14GB"
        
        # Training status
        if docker exec quigley_train test -f /workspace/quigley/training.log 2>/dev/null; then
            echo -e "  ${GREEN}🚀${NC} Training: In corso"
            docker exec quigley_train tail -5 /workspace/quigley/training.log 2>/dev/null | head -5
        else
            echo -e "  ${YELLOW}⏳${NC} Training: In attesa del download"
        fi
    else
        echo -e "  ${RED}❌${NC} Container: Non attivo"
    fi
    
    echo ""
    echo -e "${YELLOW}📚 DOCUMENTI${NC}"
    for dir in documents/*/; do
        name=$(basename "$dir")
        count=$(find "$dir" -type f 2>/dev/null | wc -l)
        if [ $count -gt 0 ]; then
            echo -e "  ${GREEN}✅${NC} $name ($count file)"
        else
            echo -e "  ${YELLOW}⏳${NC} $name (vuoto)"
        fi
    done
    
    echo ""
    echo -e "${YELLOW}💾 DATASET${NC}"
    if [ -f data/quigley_combined_dataset.jsonl ]; then
        lines=$(wc -l < data/quigley_combined_dataset.jsonl)
        echo -e "  ${GREEN}✅${NC} Conversazioni: $lines"
    fi
    if [ -f data/rag_chunks.json ]; then
        chunks=$(jq length data/rag_chunks.json 2>/dev/null || echo "?")
        echo -e "  ${GREEN}✅${NC} RAG chunks: $chunks"
    fi
}

cmd_logs() {
    echo -e "${YELLOW}📜 LOG TRAINING${NC}"
    if docker ps | grep -q quigley_train; then
        docker exec quigley_train tail -50 /workspace/quigley/training.log 2>/dev/null || \
        docker exec quigley_train tail -20 /workspace/quigley/auto_training.log 2>/dev/null || \
        echo "Nessun log disponibile"
    else
        echo "Container non attivo"
    fi
}

cmd_notify() {
    echo -e "${YELLOW}🔔 Avvio notifica quando il training inizia...${NC}"
    echo "Premi Ctrl+C per uscire"
    echo ""
    ./notify_when_training_starts.sh
}

cmd_add_doc() {
    if [ -z "$1" ]; then
        echo -e "${RED}❌${NC} Specifica il percorso del PDF/TXT"
        echo "Uso: ./quigley_manager.sh add-doc /path/to/documento.pdf"
        exit 1
    fi
    
    DOC_PATH="$1"
    if [ ! -f "$DOC_PATH" ]; then
        echo -e "${RED}❌${NC} File non trovato: $DOC_PATH"
        exit 1
    fi
    
    echo -e "${YELLOW}📄 Aggiunta documento: $(basename $DOC_PATH)${NC}"
    
    # Copia nel container
    docker cp "$DOC_PATH" quigley_train:/workspace/quigley/temp_doc/
    
    # Processa
    docker exec quigley_train python3 /workspace/quigley/scripts/add_quigley_document.py \
        /workspace/quigley/temp_doc/$(basename "$DOC_PATH")
    
    echo -e "${GREEN}✅ Documento aggiunto!${NC}"
}

cmd_chat() {
    echo -e "${YELLOW}🎓 Avvio chat con Quigley (Xortron + RAG)...${NC}"
    
    # Verifica che llama-server sia attivo
    if ! curl -s http://localhost:8080/health > /dev/null 2>&1; then
        echo -e "${YELLOW}⚠️  llama-server non attivo su porta 8080${NC}"
        echo "Avvio server..."
        ~/llama.cpp/build/bin/llama-server \
            -m ~/llama.cpp/models/Xortron_GGUF_Q8.gguf \
            --host 0.0.0.0 --port 8080 &
        sleep 5
    fi
    
    python3 scripts/quigley_chat.py --rag
}

cmd_stop() {
    echo -e "${YELLOW}🛑 Arresto container...${NC}"
    docker stop quigley_train 2>/dev/null || true
    echo -e "${GREEN}✅ Container arrestato${NC}"
}

cmd_start() {
    echo -e "${YELLOW}🚀 Avvio container...${NC}"
    
    if docker ps | grep -q quigley_train; then
        echo -e "${GREEN}✅ Container già attivo${NC}"
    else
        docker start quigley_train 2>/dev/null || {
            echo "Creazione nuovo container..."
            docker run -d --name quigley_train --gpus all --ipc=host \
                --ulimit memlock=-1 --ulimit stack=67108864 \
                -v $(pwd):/workspace/quigley \
                -v huggingface_cache:/root/.cache/huggingface \
                -w /workspace/quigley \
                quigley-lora-train:latest \
                tail -f /dev/null
        }
    fi
    
    # Riavvia monitoraggio
    docker exec quigley_train bash /workspace/quigley/scripts/auto_training_starter.sh 2>/dev/null || true
    echo -e "${GREEN}✅ Container attivo e monitoraggio avviato${NC}"
}

cmd_merge_lora() {
    echo -e "${YELLOW}🔧 Merge LoRA con Xortron...${NC}"
    
    LORA_PATH="${1:-models/quigley_lora_v1}"
    
    if [ ! -d "$LORA_PATH" ]; then
        echo -e "${RED}❌${NC} LoRA non trovata: $LORA_PATH"
        echo "Assicurati che il training sia completato"
        exit 1
    fi
    
    echo "Conversione LoRA → GGUF..."
    docker exec quigley_train python3 /workspace/quigley/scripts/convert_lora_to_gguf.py \
        --lora /workspace/quigley/$LORA_PATH \
        --output /workspace/quigley/models/quigley_xortron_merged.gguf
    
    echo -e "${GREEN}✅ Modello mergato: models/quigley_xortron_merged.gguf${NC}"
}

cmd_help() {
    print_header
    echo "Comandi disponibili:"
    echo ""
    echo "  ${GREEN}status${NC}        - Stato del progetto e download"
    echo "  ${GREEN}logs${NC}          - Mostra log training"
    echo "  ${GREEN}notify${NC}        - Notifica quando il training inizia"
    echo "  ${GREEN}start${NC}         - Avvia container"
    echo "  ${GREEN}stop${NC}          - Arresta container"
    echo "  ${GREEN}add-doc <file>${NC} - Aggiungi PDF/TXT di Quigley"
    echo "  ${GREEN}chat${NC}          - Chat con Xortron + RAG"
    echo "  ${GREEN}merge${NC}         - Merge LoRA con Xortron"
    echo "  ${GREEN}help${NC}          - Questo messaggio"
    echo ""
    echo "Esempi:"
    echo "  ./quigley_manager.sh status"
    echo "  ./quigley_manager.sh add-doc documents/evolution_of_civilizations/evo_civ.pdf"
    echo "  ./quigley_manager.sh notify"
}

# ==================== MAIN ====================

case "${1:-help}" in
    status)
        print_header
        cmd_status
        ;;
    logs)
        cmd_logs
        ;;
    notify)
        cmd_notify
        ;;
    start)
        cmd_start
        ;;
    stop)
        cmd_stop
        ;;
    add-doc)
        cmd_add_doc "$2"
        ;;
    chat)
        cmd_chat
        ;;
    merge)
        cmd_merge_lora "$2"
        ;;
    help|--help|-h)
        cmd_help
        ;;
    *)
        echo -e "${RED}❌${NC} Comando sconosciuto: $1"
        echo "Usa: ./quigley_manager.sh help"
        exit 1
        ;;
esac
