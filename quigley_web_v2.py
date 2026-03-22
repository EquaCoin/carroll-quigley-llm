#!/usr/bin/env python3
import http.server
import socketserver
import json
import urllib.request

PORT = 3001
API_URL = "http://localhost:8080"

HTML = '''<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <title>🎓 Carroll Quigley</title>
    <style>
        body { font-family: Georgia, serif; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); color: #eee; min-height: 100vh; padding: 20px; margin: 0; }
        .container { max-width: 900px; margin: 0 auto; }
        header { text-align: center; padding: 20px 0; border-bottom: 2px solid #e94560; margin-bottom: 20px; }
        h1 { color: #e94560; margin: 0; }
        .subtitle { color: #888; font-style: italic; }
        #chat { background: rgba(255,255,255,0.05); border-radius: 10px; padding: 20px; min-height: 300px; margin-bottom: 20px; }
        .msg { margin: 10px 0; padding: 15px; border-radius: 8px; }
        .user { background: rgba(233, 69, 96, 0.2); margin-left: 50px; }
        .bot { background: rgba(69, 233, 150, 0.1); margin-right: 50px; }
        .input-area { display: flex; gap: 10px; }
        input { flex: 1; padding: 15px; border: 2px solid #333; border-radius: 8px; background: #0f0f23; color: #fff; font-size: 16px; }
        button { padding: 15px 30px; background: #e94560; color: white; border: none; border-radius: 8px; cursor: pointer; font-size: 16px; }
        button:hover { background: #ff6b6b; }
        button:disabled { background: #555; }
        .loading { color: #888; font-style: italic; padding: 20px; text-align: center; }
        .suggestions { margin: 15px 0; display: flex; flex-wrap: wrap; gap: 8px; }
        .sugg { background: rgba(255,255,255,0.1); padding: 6px 12px; border-radius: 15px; cursor: pointer; font-size: 13px; }
        .sugg:hover { background: rgba(233, 69, 96, 0.3); }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🎓 Carroll Quigley</h1>
            <p class="subtitle">Historian & Professor at Georgetown University (1910-1977)</p>
        </header>
        
        <div class="suggestions">
            <span class="sugg" onclick="ask('Qual è la tua teoria sul ciclo delle civiltà?')">Ciclo civiltà</span>
            <span class="sugg" onclick="ask('Spiega il concetto di strumentalità')">Strumentalità</span>
            <span class="sugg" onclick="ask('Cosa intendi per La Rete?')">La Rete</span>
            <span class="sugg" onclick="ask('Chi era Cecil Rhodes?')">Cecil Rhodes</span>
        </div>
        
        <div id="chat">
            <div class="msg bot"><strong>Quigley:</strong><br>Sono Carroll Quigley. Cosa vorresti sapere?</div>
        </div>
        
        <div class="input-area">
            <input type="text" id="q" placeholder="Fai una domanda..." onkeypress="if(event.key==='Enter') send()">
            <button id="btn" onclick="send()">Invia</button>
        </div>
    </div>

    <script>
        function ask(text) { document.getElementById('q').value = text; send(); }
        
        async function send() {
            const input = document.getElementById('q');
            const btn = document.getElementById('btn');
            const chat = document.getElementById('chat');
            const q = input.value.trim();
            if (!q) return;
            
            chat.innerHTML += `<div class="msg user"><strong>Tu:</strong><br>${escape(q)}</div>`;
            input.value = ''; input.disabled = true; btn.disabled = true;
            chat.innerHTML += `<div class="loading" id="load">Quigley sta riflettendo...</div>`;
            chat.scrollTop = chat.scrollHeight;
            
            try {
                const r = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({prompt: q})
                });
                document.getElementById('load').remove();
                if (!r.ok) throw new Error('Errore HTTP: ' + r.status);
                const data = await r.json();
                const ans = data.content || data.text || 'Errore';
                chat.innerHTML += `<div class="msg bot"><strong>Quigley:</strong><br>${escape(ans)}</div>`;
            } catch(e) {
                document.getElementById('load').remove();
                chat.innerHTML += `<div class="msg" style="background:rgba(255,0,0,0.2)"><strong>Errore:</strong> ${escape(e.message)}</div>`;
            }
            input.disabled = false; btn.disabled = false; input.focus();
            chat.scrollTop = chat.scrollHeight;
        }
        
        function escape(t) {
            const d = document.createElement('div');
            d.textContent = t;
            return d.innerHTML.replace(/\\n/g, '<br>');
        }
    </script>
</body>
</html>'''

class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML.encode())
        else:
            self.send_error(404)
    
    def do_POST(self):
        if self.path == '/api/chat':
            try:
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])).decode())
                prompt = data.get('prompt', '')
                
                req = urllib.request.Request(
                    f"{API_URL}/completion",
                    data=json.dumps({
                        "prompt": f"Sei Carroll Quigley. Rispondi in italiano.\\n\\nDomanda: {prompt}\\n\\nRisposta:",
                        "n_predict": 300,
                        "temperature": 0.7,
                        "top_p": 0.9
                    }).encode(),
                    headers={'Content-Type': 'application/json'}
                )
                
                with urllib.request.urlopen(req, timeout=120) as r:
                    result = json.loads(r.read().decode())
                    content = result.get('content', 'Nessuna risposta')
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'content': content}).encode())
                
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        else:
            self.send_error(404)
    
    def log_message(self, *args): pass

print(f"🌐 http://localhost:{PORT}")
with socketserver.TCPServer(("", PORT), Handler) as httpd:
    httpd.serve_forever()
