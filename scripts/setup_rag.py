#!/usr/bin/env python3
"""
Setup RAG (Retrieval Augmented Generation) per Carroll Quigley.
Crea indice vettoriale FAISS per ricerca semantica sul testo.
"""

import json
import pickle
import os
import sys
from pathlib import Path
from typing import List, Dict
import numpy as np

# Configurazione
DATA_DIR = Path("/home/aintel/quigley_training/data")
RAG_DB_DIR = Path("/home/aintel/quigley_training/rag_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~80MB, veloce e buono

def load_chunks() -> List[Dict]:
    """Carica i chunk RAG"""
    with open(DATA_DIR / "rag_chunks.json", 'r') as f:
        return json.load(f)

def setup_faiss_index(chunks: List[Dict]):
    """Crea indice FAISS con embeddings"""
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
    except ImportError as e:
        print(f"❌ Dipendenze mancanti: {e}")
        print("   Installa con: pip install sentence-transformers faiss-cpu")
        return None
    
    print(f"📥 Caricamento modello embeddings: {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Estrai testi
    texts = [chunk["text"] for chunk in chunks]
    print(f"   Generazione embeddings per {len(texts)} chunk...")
    
    # Genera embeddings (batch per risparmiare memoria)
    batch_size = 32
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        embeddings.extend(batch_embeddings)
        if (i // batch_size) % 10 == 0:
            print(f"   Progresso: {min(i+batch_size, len(texts))}/{len(texts)}")
    
    embeddings = np.array(embeddings).astype('float32')
    
    # Crea indice FAISS
    print("\n🔧 Creazione indice FAISS...")
    dimension = embeddings.shape[1]
    
    # Usa IndexFlatIP per similarità coseno (normalizzando i vettori)
    # Oppure IndexFlatL2 per distanza euclidea
    index = faiss.IndexFlatIP(dimension)
    
    # Normalizza per similarità coseno
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    print(f"   Indice creato: {index.ntotal} vettori, dimensione {dimension}")
    
    # Salva indice
    faiss.write_index(index, str(RAG_DB_DIR / "quigley_faiss.index"))
    
    # Salva metadati
    metadata = {
        "chunks": chunks,
        "embedding_model": EMBEDDING_MODEL,
        "dimension": dimension,
        "num_vectors": index.ntotal
    }
    with open(RAG_DB_DIR / "rag_metadata.pkl", 'wb') as f:
        pickle.dump(metadata, f)
    
    # Salva anche il modello (per uso futuro)
    model.save(str(RAG_DB_DIR / "embedding_model"))
    
    return index, metadata

def test_rag():
    """Testa il sistema RAG con una query di esempio"""
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
    except ImportError:
        print("❌ Dipendenze mancanti per test")
        return
    
    print("\n🧪 Test RAG...")
    
    # Carica indice e modello
    index = faiss.read_index(str(RAG_DB_DIR / "quigley_faiss.index"))
    with open(RAG_DB_DIR / "rag_metadata.pkl", 'rb') as f:
        metadata = pickle.load(f)
    
    model = SentenceTransformer(str(RAG_DB_DIR / "embedding_model"))
    
    # Query di test
    test_queries = [
        "What does Quigley say about financial elites and banking networks?",
        "How does Quigley analyze the causes of World War I?",
        "What is the role of secret societies in history according to Quigley?",
        "How does Quigley describe the evolution of Western civilization?"
    ]
    
    for query in test_queries:
        print(f"\n❓ Query: {query}")
        
        # Genera embedding query
        query_embedding = model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Cerca
        k = 3  # top 3 risultati
        scores, indices = index.search(query_embedding.astype('float32'), k)
        
        print(f"   Top {k} risultati:")
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            chunk = metadata["chunks"][idx]
            preview = chunk["text"][:150].replace('\n', ' ')
            print(f"   {i+1}. [score: {score:.3f}] {preview}...")

def main():
    print("="*60)
    print("🧠 Setup RAG per Carroll Quigley - Tragedy and Hope")
    print("="*60)
    
    # Crea directory
    RAG_DB_DIR.mkdir(exist_ok=True)
    
    # Carica chunk
    print("\n📂 Caricamento chunk...")
    chunks = load_chunks()
    print(f"   Trovati {len(chunks)} chunk")
    
    # Setup indice
    result = setup_faiss_index(chunks)
    
    if result:
        index, metadata = result
        print(f"\n✅ Indice RAG creato con successo!")
        print(f"   Location: {RAG_DB_DIR}")
        print(f"   Chunk indicizzati: {metadata['num_vectors']}")
        print(f"   Modello: {metadata['embedding_model']}")
        
        # Test
        test_rag()
    else:
        print("\n⚠️ Setup RAG fallito - verifica dipendenze")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
