#!/usr/bin/env python3
"""🧪 Test rapido Quigley RAG"""

import os
import pickle
import subprocess
from pathlib import Path

RAG_DIR = Path.home() / "quigley_training/rag_db"

def load_rag():
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        
        index = faiss.read_index(str(RAG_DIR / "quigley_faiss.index"))
        
        with open(RAG_DIR / "rag_metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        embedder = SentenceTransformer(str(RAG_DIR / "embedding_model"))
        
        return index, metadata, embedder
    except Exception as e:
        print(f"❌ Errore: {e}")
        return None, None, None

def search_context(query, index, metadata, embedder, k=3):
    query_vec = embedder.encode([query])
    distances, indices = index.search(query_vec, k)
    
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(metadata['chunks']):
            results.append(metadata['chunks'][idx])
    return results

def ask_quigley(question, contexts):
    # Estrai testo dai chunk (che sono dizionari)
    texts = [ctx['text'] if isinstance(ctx, dict) else ctx for ctx in contexts[:2]]
    context = "\n\n---\n\n".join(texts)
    
    prompt = f"""Sei Carroll Quigley. Rispondi alla domanda basandoti sul seguente contesto dai tuoi scritti.

CONTESTO:
{context}

DOMANDA: {question}

RISPONDI IN PRIMA PERSONA:"""
    
    result = subprocess.run(
        ["ollama", "run", "quigley-v3"],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=120
    )
    return result.stdout.strip()

def main():
    print("🎯 Test Quigley RAG")
    print("="*70)
    
    # Test 1: Carica RAG
    print("\n📚 Caricamento RAG...")
    index, metadata, embedder = load_rag()
    if index is None:
        print("❌ Fallito")
        return
    print(f"✅ {len(metadata['chunks'])} chunks caricati")
    
    # Test 2: Ricerca
    question = "Cos'è l'Anglo-American Establishment?"
    print(f"\n🔍 Ricerca: '{question}'")
    contexts = search_context(question, index, metadata, embedder, k=2)
    print(f"✅ Trovati {len(contexts)} contesti")
    for i, ctx in enumerate(contexts[:1]):
        text = ctx['text'] if isinstance(ctx, dict) else ctx
        print(f"\n📄 Contesto {i+1} (prime 200 char):\n{text[:200]}...")
    
    # Test 3: Query a Ollama
    print("\n🧠 Interrogazione modello...")
    try:
        answer = ask_quigley(question, contexts)
        print(f"\n📜 Risposta Quigley:\n{answer[:800]}{'...' if len(answer) > 800 else ''}")
    except subprocess.TimeoutExpired:
        print("⚠️ Timeout - il modello sta impiegando troppo tempo")
    except Exception as e:
        print(f"❌ Errore: {e}")
    
    print("\n" + "="*70)
    print("✅ Test completato!")

if __name__ == "__main__":
    main()
