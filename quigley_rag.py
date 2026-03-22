#!/usr/bin/env python3
"""🎯 Quigley RAG - Retrieval Augmented Generation"""
import pickle
import faiss
from sentence_transformers import SentenceTransformer
import subprocess
from pathlib import Path

RAG_DIR = Path.home() / "quigley_training/rag_db"

def main():
    print("📚 Caricamento RAG...")
    index = faiss.read_index(str(RAG_DIR / "quigley_faiss.index"))
    with open(RAG_DIR / "rag_metadata.pkl", 'rb') as f:
        meta = pickle.load(f)
    embedder = SentenceTransformer(str(RAG_DIR / "embedding_model"))
    
    print(f"✅ {len(meta['chunks'])} chunks pronti")
    
    while True:
        q = input("\n🧑 Domanda (o 'quit'): ").strip()
        if q in ('quit', 'q', ''):
            break
        
        # Cerca
        vec = embedder.encode([q])
        _, idxs = index.search(vec, 2)
        
        contexts = []
        for i in idxs[0]:
            if 0 <= i < len(meta['chunks']):
                contexts.append(meta['chunks'][i]['text'])
        
        print(f"   🔍 Trovati {len(contexts)} passaggi")
        
        # Chiedi a Ollama
        ctx = "\n\n".join(contexts)
        prompt = f"Sei Carroll Quigley. Rispondi in italiano.\n\nCONTESTO:\n{ctx}\n\nDOMANDA: {q}\n\nRISPONDI:"
        
        print("   🧠 Generazione...")
        r = subprocess.run(
            ["ollama", "run", "quigley-merged"],
            input=prompt, capture_output=True, text=True, timeout=60
        )
        
        print(f"\n📜 Quigley: {r.stdout[:500]}{'...' if len(r.stdout) > 500 else ''}")
    
    print("\n👋 Arrivederci!")

if __name__ == "__main__":
    main()
