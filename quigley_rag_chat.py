#!/usr/bin/env python3
"""🎯 Quigley RAG Chat - Combina retrieval + LLM"""

import os
import pickle
import subprocess
from pathlib import Path

RAG_DIR = Path.home() / "quigley_training/rag_db"

def load_rag():
    """Carica database RAG."""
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
    """Cerca contesto rilevante."""
    query_vec = embedder.encode([query])
    distances, indices = index.search(query_vec, k)
    
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(metadata['chunks']):
            results.append(metadata['chunks'][idx])
    return results

def ask_quigley(question, contexts):
    """Chiedi al modello con contesto."""
    # Estrai testo dai chunk (che sono dizionari)
    texts = [ctx['text'] if isinstance(ctx, dict) else ctx for ctx in contexts[:2]]
    context = "\n\n---\n\n".join(texts)
    
    prompt = f"""Sei Carroll Quigley. Rispondi in italiano alla domanda basandoti sul seguente contesto dai tuoi scritti.

CONTESTO:
{context}

DOMANDA: {question}

RISPONDI IN PRIMA PERSONA:"""
    
    result = subprocess.run(
        ["ollama", "run", "quigley-v3"],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=90
    )
    return result.stdout.strip()

def main():
    print("="*70)
    print("🎯 Quigley RAG Chat")
    print("="*70)
    
    print("\n📚 Caricamento...")
    index, metadata, embedder = load_rag()
    
    if index is None:
        return
    
    print(f"   ✅ {len(metadata['chunks'])} chunks caricati")
    print("\n💬 Scrivi 'quit' per uscire")
    print("-"*70)
    
    while True:
        try:
            question = input("\n🧑 Tu: ").strip()
            if not question or question.lower() in ('quit', 'q'):
                break
            
            print("   🔍 Ricerca...")
            contexts = search_context(question, index, metadata, embedder, k=2)
            
            print("   🧠 Generazione...")
            answer = ask_quigley(question, contexts)
            
            print(f"\n📜 Quigley: {answer[:500]}{'...' if len(answer) > 500 else ''}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Errore: {e}")
    
    print("\n👋 Arrivederci!")

if __name__ == "__main__":
    main()
