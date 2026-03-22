#!/bin/bash
# Monitora il download e avvia automaticamente il training

cd /workspace/quigley

LOG_FILE="/workspace/quigley/auto_training.log"
MODEL_DIR="/workspace/quigley/models/mistral_7b"

echo "$(date): 🔍 Avvio monitoraggio download..." | tee -a $LOG_FILE

# Attendi che tutti i file safetensors siano completi
while true; do
    sleep 30
    
    # Controlla se esistono tutti e 3 i file
    if [ -f "$MODEL_DIR/model-00001-of-00003.safetensors" ] && \
       [ -f "$MODEL_DIR/model-00002-of-00003.safetensors" ] && \
       [ -f "$MODEL_DIR/model-00003-of-00003.safetensors" ]; then
        
        # Verifica dimensione (deve essere > 4GB ciascuno)
        SIZE1=$(stat -c%s "$MODEL_DIR/model-00001-of-00003.safetensors" 2>/dev/null || echo 0)
        SIZE2=$(stat -c%s "$MODEL_DIR/model-00002-of-00003.safetensors" 2>/dev/null || echo 0)
        SIZE3=$(stat -c%s "$MODEL_DIR/model-00003-of-00003.safetensors" 2>/dev/null || echo 0)
        
        if [ $SIZE1 -gt 4000000000 ] && [ $SIZE2 -gt 4000000000 ] && [ $SIZE3 -gt 4000000000 ]; then
            echo "$(date): ✅ Download completato! Avvio training..." | tee -a $LOG_FILE
            break
        fi
    fi
    
    # Stampa progresso
    COMPLETED=$(ls $MODEL_DIR/model-*.safetensors 2>/dev/null | wc -l)
    TOTAL_SIZE=$(du -sh $MODEL_DIR 2>/dev/null | cut -f1)
    echo "$(date): ⏳ Attesa... File completati: $COMPLETED/3 | Dimensione: $TOTAL_SIZE" | tee -a $LOG_FILE
done

# Verifica file necessari
for file in config.json tokenizer.model tokenizer.json; do
    if [ ! -f "$MODEL_DIR/$file" ]; then
        echo "$(date): ⚠️  Manca $file, download in corso..." | tee -a $LOG_FILE
    fi
done

# Attendi altri file se necessario
sleep 10

# Avvia training
echo "$(date): 🚀 AVVIO TRAINING QUIGLEY LORA!" | tee -a $LOG_FILE
echo "$(date): 📊 Dataset: $(wc -l < /workspace/quigley/data/quigley_combined_dataset.jsonl) conversazioni" | tee -a $LOG_FILE
echo "$(date): 🎮 GPU: $(nvidia-smi -L | head -1)" | tee -a $LOG_FILE

python3 scripts/train_quigley_lora.py 2>&1 | tee -a /workspace/quigley/training.log

echo "$(date): ✅ Training completato!" | tee -a $LOG_FILE
