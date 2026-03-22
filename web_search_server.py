#!/usr/bin/env python3
"""
Server di ricerca web per Historian-Quigley
Aggiunge risultati di ricerca al contesto del modello
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import json
import re
from urllib.parse import quote_plus

app = Flask(__name__)
CORS(app)

def search_duckduckgo(query, num_results=5):
    """
    Cerca su DuckDuckGo e restituisce i risultati
    """
    try:
        # Usa l'API HTML di DuckDuckGo
        from duckduckgo_search import DDGS
        
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))
            
        formatted_results = []
        for i, r in enumerate(results, 1):
            formatted_results.append({
                "title": r.get('title', ''),
                "body": r.get('body', '')[:500] + "..." if len(r.get('body', '')) > 500 else r.get('body', ''),
                "href": r.get('href', '')
            })
        
        return formatted_results
    except Exception as e:
        print(f"Errore ricerca: {e}")
        return []

def search_wikipedia(query):
    """
    Cerca su Wikipedia per informazioni enciclopediche
    """
    try:
        # Wikipedia API
        search_term = quote_plus(query)
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{search_term}"
        
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return [{
                "title": data.get('title', ''),
                "body": data.get('extract', '')[:800] + "..." if len(data.get('extract', '')) > 800 else data.get('extract', ''),
                "href": data.get('content_urls', {}).get('desktop', {}).get('page', '')
            }]
    except Exception as e:
        print(f"Errore Wikipedia: {e}")
    
    return []

@app.route('/search', methods=['POST'])
def search():
    """
    Endpoint per la ricerca web
    """
    data = request.json
    query = data.get('query', '')
    use_web = data.get('use_web', False)
    
    if not use_web or not query:
        return jsonify({"results": [], "context": ""})
    
    print(f"🔍 Ricerca web per: {query}")
    
    # Cerca sia su DuckDuckGo che Wikipedia
    ddgs_results = search_duckduckgo(query, num_results=3)
    wiki_results = search_wikipedia(query)
    
    all_results = wiki_results + ddgs_results
    
    # Crea un contesto dai risultati
    context_parts = []
    context_parts.append("INFORMAZIONI AGGIUNTIVE DAL WEB:")
    context_parts.append("")
    
    for i, result in enumerate(all_results[:4], 1):
        context_parts.append(f"[{i}] {result['title']}")
        context_parts.append(f"    {result['body']}")
        context_parts.append("")
    
    context = "\n".join(context_parts)
    
    return jsonify({
        "results": all_results,
        "context": context
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    print("🌐 Server ricerca web avviato su http://localhost:8082")
    app.run(host='127.0.0.1', port=8082, debug=False)
