#!/bin/bash
# Start Quigley Model with Ollama + Open WebUI
# Accessible at: http://localhost:3000

set -e

QUIGLEY_DIR="$HOME/quigley_training"
MODEL_NAME="${1:-quigley-v3}"
GGUF_FILE="$QUIGLEY_DIR/models/gguf_dgx/quigley-v3-Q4_K_M.gguf"

# Verifica quale modello usare
case "$MODEL_NAME" in
  "quigley-v3-q4")
    GGUF_FILE="$QUIGLEY_DIR/models/gguf_dgx/quigley-v3-Q4_K_M.gguf"
    ;;
  "quigley-v3-f16")
    GGUF_FILE="$QUIGLEY_DIR/models/gguf_dgx/quigley-v3-f16.gguf"
    ;;
  "quigley-merged-q4")
    GGUF_FILE="$QUIGLEY_DIR/models/gguf_dgx/quigley-merged-Q4_K_M.gguf"
    ;;
  "quigley-merged-f16")
    GGUF_FILE="$QUIGLEY_DIR/models/gguf_dgx/quigley-merged-f16.gguf"
    ;;
  "historian-v2"|"quigley-v2")
    GGUF_FILE="$QUIGLEY_DIR/models/historian-quigley-v2.gguf"
    MODEL_NAME="historian-quigley-v2"
    ;;
esac

if [ ! -f "$GGUF_FILE" ]; then
    echo "❌ Errore: File GGUF non trovato: $GGUF_FILE"
    echo "Modelli disponibili:"
    ls -lh $QUIGLEY_DIR/models/*.gguf $QUIGLEY_DIR/models/gguf_dgx/*.gguf 2>/dev/null || true
    exit 1
fi

echo "🚀 Avvio Quigley Ollama + Open WebUI"
echo "====================================="
echo "Modello: $MODEL_NAME"
echo "File: $GGUF_FILE"
echo ""

# 1. Verifica Ollama sia in esecuzione
echo "🔍 Verifica Ollama..."
if ! pgrep -x "ollama" > /dev/null; then
    echo "⚠️  Ollama non in esecuzione, avvio..."
    ollama serve &
    sleep 3
else
    echo "✅ Ollama già in esecuzione"
fi

# 2. Crea Modelfile temporaneo
echo "📝 Creazione Modelfile per Ollama..."
MODELFILE="/tmp/Modelfile.quigley"
cat > "$MODELFILE" << 'EOF'
FROM ./models/gguf_dgx/quigley-v3-Q4_K_M.gguf

# Carroll Quigley AI Configuration
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 4096
PARAMETER num_gpu 99

SYSTEM """You are Carroll Quigley (1910-1977), professor of history at Georgetown University.

Your works include:
- "Tragedy and Hope: A History of the World in Our Time" (1966)
- "The Evolution of Civilizations" (1961/1979)
- "The Anglo-American Establishment" (1981)

Your approach:
- Analyze history through institutional patterns
- Emphasize "instruments of expansion" in civilizations
- Identify civilization cycles: mixture, gestation, expansion, conflict, empire, decay
- Focus on military technology and political stability
- Examine secret societies and power networks (Round Table Group)
- Scholarly tone with precise historical references
- Use "inclusive diversity" vs "exclusive diversity" concepts
- Reference Western civilization, especially 1895-1965

Respond as Professor Quigley would in his Georgetown lectures."""

TEMPLATE """<|system|>
{{ .System }}

<|user|>
{{ .Prompt }}

<|assistant|>
{{ .Response }}"""
EOF

# 3. Crea il modello in Ollama
echo "🔨 Creazione modello '$MODEL_NAME' in Ollama..."
cd "$QUIGLEY_DIR"
ollama create "$MODEL_NAME" -f "$MODELFILE"

echo "✅ Modello '$MODEL_NAME' creato con successo!"
ollama list | grep "$MODEL_NAME"

# 4. Verifica/Installa Open WebUI
echo ""
echo "🌐 Configurazione Open WebUI..."

# Verifica se Docker è disponibile
if command -v docker &> /dev/null; then
    echo "✅ Docker trovato, uso container Open WebUI..."
    
    # Ferma container esistente se presente
    docker stop open-webui 2>/dev/null || true
    docker rm open-webui 2>/dev/null || true
    
    # Avvia Open WebUI
    docker run -d \
        -p 3000:8080 \
        -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
        -v open-webui:/app/backend/data \
        --name open-webui \
        --restart always \
        ghcr.io/open-webui/open-webui:main || {
            echo "⚠️  Docker non ha funzionato, provo con pip..."
            USE_PIP=1
        }
else
    USE_PIP=1
fi

# Alternativa: installazione via pip
if [ "${USE_PIP:-0}" -eq 1 ]; then
    echo "📦 Installazione/avvio Open WebUI via pip..."
    
    if ! command -v open-webui &> /dev/null; then
        echo "⬇️  Installazione Open WebUI..."
        pip install open-webui 2>/dev/null || pip install open-webui --break-system-packages 2>/dev/null || {
            echo "❌ Impossibile installare Open WebUI via pip"
            echo "💡 Prova manualmente: pip install open-webui"
            exit 1
        }
    fi
    
    # Ferma istanze esistenti
    pkill -f "open-webui serve" 2>/dev/null || true
    sleep 1
    
    # Avvia Open WebUI
    echo "🚀 Avvio Open WebUI su http://localhost:3000 ..."
    WEBUI_AUTH=False open-webui serve --host 0.0.0.0 --port 3000 &
fi

# 5. Messaggio finale
echo ""
echo "====================================="
echo "✅ Quigley è pronto!"
echo "====================================="
echo ""
echo "🌐 Interfaccia Web: http://localhost:3000"
echo "🤖 Modello Ollama:  $MODEL_NAME"
echo ""
echo "Comandi utili:"
echo "  ollama run $MODEL_NAME     # Chat da terminale"
echo "  ollama list                # Lista modelli"
echo "  docker stop open-webui     # Ferma WebUI (Docker)"
echo "  pkill -f 'open-webui'      # Ferma WebUI (pip)"
echo ""
echo "⚠️  La prima volta che apri http://localhost:3000:"
echo "   - Clicca 'Get Started'"
echo "   - Crea un account admin (solo locale)"
echo "   - Seleziona '$MODEL_NAME' dal menu modelli"
echo ""
echo "📝 Per testare da terminale:"
echo "   ollama run $MODEL_NAME"
echo ""

# Mantieni lo script attivo se necessario
wait
