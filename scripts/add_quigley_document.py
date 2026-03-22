#!/usr/bin/env python3
"""
Aggiunge un nuovo documento di Quigley al dataset di training.
Supporta: PDF, TXT, EPUB
"""
import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime

# Configurazione
DOCUMENTS_DIR = Path("documents")
DATA_DIR = Path("data")
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128

def clean_text(text):
    """Pulisci testo estratto"""
    # Rimuovi spazi multipli
    text = re.sub(r'\s+', ' ', text)
    # Rimuovi linee vuote multiple
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Dividi testo in chunks con overlap"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Trova fine periodo o paragrafo
        if end < len(text):
            # Cerca l'ultimo punto seguito da spazio o newline
            last_period = chunk.rfind('. ')
            last_newline = chunk.rfind('\n\n')
            break_point = max(last_period, last_newline)
            
            if break_point > chunk_size * 0.7:  # Almeno 70% del chunk
                chunk = chunk[:break_point + 1]
                end = start + break_point + 1
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return chunks

def extract_pdf_text(pdf_path):
    """Estrai testo da PDF"""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return clean_text(text)
    except ImportError:
        print("❌ PyMuPDF non installato. Installa con: pip install PyMuPDF")
        sys.exit(1)

def extract_txt_text(txt_path):
    """Leggi file TXT"""
    with open(txt_path, 'r', encoding='utf-8') as f:
        return clean_text(f.read())

def generate_quigley_qa(chunk, doc_title):
    """Genera domande/risposte in stile Quigley da un chunk"""
    qa_pairs = []
    
    # Pattern per identificare sezioni interessanti
    patterns = [
        (r'\b\d{4}\b', 'chronology'),  # Date
        (r'[A-Z][a-z]+ [A-Z][a-z]+ \(', 'person'),  # Nomi persone
        (r'\b(civilization|empire|dynasty|revolution|war)\b', 'concept'),
    ]
    
    # Estrai potenziali domande basate sul contenuto
    sentences = chunk.split('. ')
    
    for sent in sentences[:3]:  # Prime 3 frasi
        sent = sent.strip()
        if len(sent) > 50 and len(sent) < 300:
            # Genera domande generiche stile Quigley
            questions = [
                f"What does Quigley say about {doc_title.lower()} in this context?",
                f"How does this passage relate to {doc_title}?",
                f"What historical insight does Quigley provide here?",
            ]
            
            for q in questions[:1]:  # Una domanda per frase
                qa_pairs.append({
                    "instruction": q,
                    "input": "",
                    "output": sent,
                    "context": chunk[:500],
                    "source": doc_title
                })
    
    return qa_pairs

def process_document(doc_path, doc_type="book"):
    """Processa un documento e aggiungilo al dataset"""
    doc_path = Path(doc_path)
    doc_name = doc_path.stem
    
    print(f"📄 Processando: {doc_name}")
    
    # Estrai testo
    if doc_path.suffix.lower() == '.pdf':
        text = extract_pdf_text(doc_path)
    elif doc_path.suffix.lower() == '.txt':
        text = extract_txt_text(doc_path)
    else:
        print(f"❌ Formato non supportato: {doc_path.suffix}")
        return
    
    print(f"   ✓ Testo estratto: {len(text):,} caratteri")
    
    # Chunking
    chunks = chunk_text(text)
    print(f"   ✓ Chunks creati: {len(chunks)}")
    
    # Salva chunks
    chunks_file = DATA_DIR / f"{doc_name}_chunks.json"
    with open(chunks_file, 'w') as f:
        json.dump(chunks, f, indent=2)
    print(f"   ✓ Chunks salvati: {chunks_file}")
    
    # Genera conversazioni
    conversations = []
    for i, chunk in enumerate(chunks):
        if i % 10 == 0:  # Ogni 10 chunk
            qa_pairs = generate_quigley_qa(chunk, doc_name)
            for qa in qa_pairs:
                conversations.append({
                    "messages": [
                        {"role": "system", "content": f"You are Carroll Quigley, historian and professor at Georgetown University. You are discussing your work on {doc_name}."},
                        {"role": "user", "content": qa["instruction"]},
                        {"role": "assistant", "content": qa["output"] + f"\n\n[From: {doc_name}]"}
                    ],
                    "source": doc_name
                })
    
    # Salva conversazioni
    conv_file = DATA_DIR / f"{doc_name}_conversations.jsonl"
    with open(conv_file, 'w') as f:
        for conv in conversations:
            f.write(json.dumps(conv) + '\n')
    
    print(f"   ✓ Conversazioni generate: {len(conversations)}")
    print(f"   ✓ Salvate: {conv_file}")
    
    # Aggiorna dataset combinato
    combined_file = DATA_DIR / "quigley_combined_dataset.jsonl"
    
    # Leggi esistente
    existing = []
    if combined_file.exists():
        with open(combined_file) as f:
            existing = [json.loads(line) for line in f]
    
    # Aggiungi nuove
    existing.extend(conversations)
    
    # Salva
    with open(combined_file, 'w') as f:
        for conv in existing:
            f.write(json.dumps(conv) + '\n')
    
    print(f"   ✓ Dataset aggiornato: {combined_file} ({len(existing)} totali)")
    
    # Aggiorna RAG
    print("\n🔄 Aggiornamento RAG...")
    update_rag(doc_name, chunks)
    
    return len(chunks), len(conversations)

def update_rag(doc_name, chunks):
    """Aggiorna l'indice RAG con i nuovi chunks"""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
        import pickle
        
        rag_db = Path("rag_db")
        
        # Carica modello esistente
        model = SentenceTransformer(str(rag_db / "embedding_model"))
        index = faiss.read_index(str(rag_db / "quigley_faiss.index"))
        
        with open(rag_db / "rag_metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        current_chunks = metadata["chunks"]
        start_idx = len(current_chunks)
        
        # Crea embeddings per nuovi chunks
        print(f"   Generando embeddings per {len(chunks)} chunks...")
        embeddings = model.encode(chunks, show_progress_bar=True)
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        # Aggiungi a indice
        index.add(embeddings)
        
        # Aggiorna metadata
        for i, chunk in enumerate(chunks):
            current_chunks.append({
                "id": f"{doc_name}_{i}",
                "doc": doc_name,
                "text": chunk,
                "index": start_idx + i
            })
        
        metadata["chunks"] = current_chunks
        
        # Salva
        faiss.write_index(index, str(rag_db / "quigley_faiss.index"))
        with open(rag_db / "rag_metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"   ✓ RAG aggiornato: {len(current_chunks)} chunks totali")
        
    except Exception as e:
        print(f"   ⚠️  Errore aggiornamento RAG: {e}")

def main():
    print("="*60)
    print("📚 QUIGLEY DOCUMENT PROCESSOR")
    print("="*60)
    print()
    
    if len(sys.argv) < 2:
        print("Uso: python add_quigley_document.py <path/to/document.pdf>")
        print()
        print("Supporta:")
        print("  - PDF: documenti scansionati o testuali")
        print("  - TXT: file di testo")
        print()
        print("Esempio:")
        print("  python scripts/add_quigley_document.py documents/evolution_of_civilizations/evo_civ.pdf")
        sys.exit(1)
    
    doc_path = sys.argv[1]
    
    if not os.path.exists(doc_path):
        print(f"❌ File non trovato: {doc_path}")
        sys.exit(1)
    
    process_document(doc_path)
    
    print()
    print("="*60)
    print("✅ Documento processato con successo!")
    print("="*60)

if __name__ == "__main__":
    main()
