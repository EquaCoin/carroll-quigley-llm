#!/bin/bash
# 🌐 Avvia Quigley su localhost (Server + Web Client)

QUIGLEY_DIR="$HOME/quigley_training"

echo "🎓 Avvio Quigley Localhost"
echo "=========================="

# Verifica che llama-server esista
if [ ! -f "$QUIGLEY_DIR/llama.cpp-dgx/build/bin/llama-server" ]; then
    echo "❌ llama-server non trovato"
    exit 1
fi

# Verifica modello
if [ ! -f "$QUIGLEY_DIR/models/gguf_dgx/quigley-merged-Q4_K_M.gguf" ]; then
    echo "❌ Modello non trovato"
    exit 1
fi

# Funzione per pulizia
cleanup() {
    echo ""
    echo "🛑 Arresto servizi..."
    pkill -f "llama-server.*quigley" 2>/dev/null
    pkill -f "quigley_web_client" 2>/dev/null
    exit 0
}
trap cleanup INT TERM

# Avvia server in background
echo "🚀 Avvio llama-server su http://localhost:8080..."
"$QUIGLEY_DIR/llama.cpp-dgx/build/bin/llama-server" \
    -m "$QUIGLEY_DIR/models/gguf_dgx/quigley-merged-Q4_K_M.gguf" \
    --host 0.0.0.0 \
    --port 8080 \
    -c 8192 \
    -n 512 \
    --temp 0.7 \
    --top-p 0.9 \
    -ngl 35 \
    --system-prompt "You are Carroll Quigley, historian and professor at Georgetown University (1910-1977). You authored 'The Evolution of Civilizations' (1961) and 'Tragedy and Hope' (1966). Respond in first person using your analytical style." &

SERVER_PID=$!
echo "   PID: $SERVER_PID"

# Attendi che il server sia pronto
echo "⏳ Attesa avvio server..."
sleep 3

# Verifica server
if ! curl -s http://localhost:8080/health > /dev/null 2>&1; then
    echo "⚠️  Server non risponde, attendo altri 5 secondi..."
    sleep 5
fi

# Avvia web client
echo "🌐 Avvio web client su http://localhost:3000..."
cd "$QUIGLEY_DIR"
python3 quigley_web_client.py &
WEB_PID=$!
echo "   PID: $WEB_PID"

echo ""
echo "✅ Quigley è online!"
echo "===================="
echo "🌐 Interfaccia Web: http://localhost:3000"
echo "🔌 API Direct:      http://localhost:8080"
echo ""
echo "📚 API Endpoints:"
echo "  POST http://localhost:8080/completion"
echo "  POST http://localhost:8080/chat/completions"  
echo "  GET  http://localhost:8080/health"
echo ""
echo "💡 Esempio curl:"
echo "  curl -X POST http://localhost:8080/completion \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"prompt\": \"Qual è la tua teoria?\", \"n_predict\": 200}'"
echo ""
echo "⚠️  Premi CTRL+C per fermare tutto"
echo ""

# Attendi
wait
