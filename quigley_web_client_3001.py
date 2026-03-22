#!/usr/bin/env python3
"""
🌐 Client Web per Quigley Server
Interfaccia semplice in HTML/JS servita su localhost
"""

import http.server
import socketserver
import json
import urllib.request
import urllib.error
from pathlib import Path

PORT = 3001
API_URL = "http://localhost:8080"

HTML_PAGE = '''<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎓 Carroll Quigley - AI Historian</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Georgia', serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #eee;
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        header {
            text-align: center;
            padding: 30px 0;
            border-bottom: 2px solid #e94560;
            margin-bottom: 30px;
        }
        h1 { font-size: 2.5em; color: #e94560; margin-bottom: 10px; }
        .subtitle { color: #888; font-style: italic; }
        .chat-container {
            background: rgba(255,255,255,0.05);
            border-radius: 15px;
            padding: 20px;
            min-height: 400px;
            margin-bottom: 20px;
        }
        .message {
            margin: 15px 0;
            padding: 15px;
            border-radius: 10px;
            line-height: 1.6;
        }
        .user {
            background: rgba(233, 69, 96, 0.2);
            border-left: 4px solid #e94560;
            margin-left: 50px;
        }
        .assistant {
            background: rgba(69, 233, 150, 0.1);
            border-left: 4px solid #45e996;
            margin-right: 50px;
        }
        .input-area {
            display: flex;
            gap: 10px;
        }
        input[type="text"] {
            flex: 1;
            padding: 15px;
            border: 2px solid #333;
            border-radius: 10px;
            background: #0f0f23;
            color: #fff;
            font-size: 16px;
        }
        button {
            padding: 15px 30px;
            background: #e94560;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            transition: background 0.3s;
        }
        button:hover { background: #ff6b6b; }
        button:disabled { background: #555; cursor: not-allowed; }
        .loading {
            text-align: center;
            color: #888;
            font-style: italic;
            padding: 20px;
        }
        .suggestions {
            margin: 20px 0;
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .suggestion {
            background: rgba(255,255,255,0.1);
            padding: 8px 15px;
            border-radius: 20px;
            cursor: pointer;
            font-size: 14px;
            transition: background 0.2s;
        }
        .suggestion:hover { background: rgba(233, 69, 96, 0.3); }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🎓 Carroll Quigley</h1>
            <p class="subtitle">Historian & Professor at Georgetown University (1910-1977)</p>
            <p class="subtitle">Author of "Tragedy and Hope" and "The Evolution of Civilizations"</p>
        </header>
        
        <div class="suggestions">
            <span class="suggestion" onclick="ask('Qual è la tua teoria sul ciclo di vita delle civiltà?')">
                🔄 Ciclo delle civiltà
            </span>
            <span class="suggestion" onclick="ask('Spiega il concetto di strumentalità')">
                🛠️ Strumentalità
            </span>
            <span class="suggestion" onclick="ask('Cosa intendi per La Rete?')">
                🕸️ La Rete
            </span>
            <span class="suggestion" onclick="ask("Chi era Cecil Rhodes?")">
                👤 Cecil Rhodes
            </span>
            <span class="suggestion" onclick="ask('Come le armi influenzano la politica?')">
                ⚔️ Sistemi d'armi
            </span>
        </div>
        
        <div id="chat" class="chat-container">
            <div class="message assistant">
                <strong>Quigley:</strong><br>
                Sono Carroll Quigley, storico e professore alla Georgetown University. 
                Ho dedicato la mia vita allo studio dell'evoluzione delle civiltà e delle 
                dinamiche del potere nel XX secolo. Cosa vorresti sapere?
            </div>
        </div>
        
        <div class="input-area">
            <input type="text" id="question" placeholder="Fai una domanda a Carroll Quigley..." 
                   onkeypress="if(event.key==='Enter') sendQuestion()">
            <button id="sendBtn" onclick="sendQuestion()">Invia</button>
        </div>
    </div>

    <script>
        async function ask(question) {
            document.getElementById('question').value = question;
            await sendQuestion();
        }
        
        async function sendQuestion() {
            const input = document.getElementById('question');
            const btn = document.getElementById('sendBtn');
            const chat = document.getElementById('chat');
            const question = input.value.trim();
            
            if (!question) return;
            
            // Mostra domanda utente
            chat.innerHTML += `<div class="message user"><strong>Tu:</strong><br>${escapeHtml(question)}</div>`;
            
            // Disabilita input
            input.value = '';
            input.disabled = true;
            btn.disabled = true;
            
            // Mostra loading
            const loadingId = 'loading-' + Date.now();
            chat.innerHTML += `<div id="${loadingId}" class="loading">Quigley sta riflettendo...</div>`;
            chat.scrollTop = chat.scrollHeight;
            
            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: question })
                });
                
                const data = await response.json();
                
                // Rimuovi loading
                document.getElementById(loadingId).remove();
                
                // Mostra risposta
                const answer = data.content || data.text || 'Errore nella risposta';
                chat.innerHTML += `<div class="message assistant"><strong>Quigley:</strong><br>${escapeHtml(answer)}</div>`;
                
            } catch (error) {
                document.getElementById(loadingId).remove();
                chat.innerHTML += `<div class="message assistant" style="border-color: #e94560;"><strong>Errore:</strong><br>${escapeHtml(error.message)}</div>`;
            }
            
            // Riabilita input
            input.disabled = false;
            btn.disabled = false;
            input.focus();
            chat.scrollTop = chat.scrollHeight;
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML.replace(/\n/g, '<br>');
        }
    </script>
</body>
</html>'''

class QuigleyHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        else:
            super().do_GET()
    
    def do_POST(self):
        if self.path == '/api/chat':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode())
            prompt = data.get('prompt', '')
            
            # Chiama llama-server API
            try:
                api_req = urllib.request.Request(
                    f"{API_URL}/completion",
                    data=json.dumps({
                        "prompt": f"Sei Carroll Quigley. Rispondi in italiano.\n\nDomanda: {prompt}\n\nRisposta:",
                        "n_predict": 300,
                        "temperature": 0.7,
                        "stop": ["\nDomanda:", "\nUser:", "<|endoftext|>"]
                    }).encode(),
                    headers={'Content-Type': 'application/json'},
                    method='POST'
                )
                
                with urllib.request.urlopen(api_req, timeout=60) as response:
                    result = json.loads(response.read().decode())
                    content = result.get('content', result.get('text', 'Nessuna risposta'))
                    
                    self.send_response(200)
                    self.send_header('Content-type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    self.wfile.write(json.dumps({'content': content}).encode())
                    
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        else:
            self.send_error(404)

print(f"🌐 Client Web Quigley")
print(f"====================")
print(f"Apri nel browser: http://localhost:{PORT}")
print(f"API backend: {API_URL}")
print(f"\n⚠️  Assicurati che il server llama sia avviato:")
print(f"   ~/quigley_training/start_quigley_server.sh")
print(f"\nCTRL+C per fermare")
print("="*50)

with socketserver.TCPServer(("", PORT), QuigleyHandler) as httpd:
    httpd.serve_forever()
