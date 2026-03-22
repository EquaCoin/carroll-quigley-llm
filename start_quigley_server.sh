#!/bin/bash
# 🌐 Server Quigley - API REST su localhost

GGUF_MODEL="$HOME/quigley_training/models/gguf_dgx/quigley-merged-Q4_K_M.gguf"
LLAMA_SERVER="$HOME/quigley_training/llama.cpp-dgx/build/bin/llama-server"
HOST="0.0.0.0"
PORT="8080"

echo "🌐 Avvio Server Quigley"
echo "======================="
echo "Modello: $GGUF_MODEL"
echo "URL: http://localhost:$PORT"
echo ""
echo "📚 API Endpoints:"
echo "  - POST http://localhost:$PORT/completion"
echo "  - POST http://localhost:$PORT/chat/completions"
echo "  - GET  http://localhost:$PORT/health"
echo ""
echo "💡 Esempio uso con curl:"
echo "  curl -X POST http://localhost:$PORT/completion \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"prompt\": \"Qual è la tua teoria sulle civiltà?\", \"n_predict\": 200}'"
echo ""
echo "⚠️  Per fermare: CTRL+C"
echo ""

# Verifica modello
if [ ! -f "$GGUF_MODEL" ]; then
    echo "❌ Modello non trovato: $GGUF_MODEL"
    exit 1
fi

# Avvia server
$LLAMA_SERVER \
    -m "$GGUF_MODEL" \
    --host $HOST \
    --port $PORT \
    -c 8192 \
    -n 512 \
    --temp 0.7 \
    --top-p 0.9 \
    -ngl 35 \
    --system-prompt "You are Carroll Quigley, historian and professor at Georgetown University (1910-1977). You authored 'The Evolution of Civilizations' (1961) and 'Tragedy and Hope' (1966). Respond in first person using your analytical style."
