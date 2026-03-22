#!/bin/bash
# Notifica quando il training LoRA inizia

echo "🔔 Monitoraggio training Quigley..."
echo "Ctrl+C per uscire"
echo ""

while true; do
    sleep 30
    
    # Controlla se il training è iniziato (verifica log training)
    if docker exec quigley_train test -f /workspace/quigley/training.log 2>/dev/null; then
        # Controlla se contiene "AVVIO TRAINING" o simili
        if docker exec quigley_train grep -q "🚀" /workspace/quigley/training.log 2>/dev/null; then
            echo ""
            echo "╔════════════════════════════════════════════════════════════╗"
            echo "║  🎉 TRAINING QUIGLEY LORA INIZIATO!                        ║"
            echo "╚════════════════════════════════════════════════════════════╝"
            echo ""
            docker exec quigley_train head -20 /workspace/quigley/training.log
            echo ""
            echo "Per monitorare: docker exec quigley_train tail -f /workspace/quigley/training.log"
            break
        fi
    fi
    
    # Stampa progresso download
    docker exec quigley_train bash -c '
        du -sh /workspace/quigley/models/mistral_7b/ 2>/dev/null | cut -f1
    ' 2>/dev/null | xargs -I {} echo -ne "\r⏳ Download: {}        "
done
