#!/usr/bin/env python3
"""
Prepara il dataset di training per il modello Carroll Quigley.
Crea:
1. Dataset LoRA in formato JSONL (instruction/response)
2. Indice RAG con ChromaDB per citazioni
"""

import json
import re
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import hashlib

# Configurazione
INPUT_FILE = Path("/home/aintel/quigley_training/tragedy_and_hope.txt")
OUTPUT_DIR = Path("/home/aintel/quigley_training/data")
CHUNK_SIZE = 1000  # caratteri per chunk RAG
CHUNK_OVERLAP = 200

def clean_text(text: str) -> str:
    """Pulisce il testo da artefatti OCR"""
    # Rimuovi caratteri di formattazione pagina
    text = re.sub(r'\f', '\n', text)
    # Normalizza spazi multipli
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n\n\n+', '\n\n', text)
    return text.strip()

def split_into_paragraphs(text: str) -> List[str]:
    """Divide il testo in paragrafi"""
    paragraphs = text.split('\n\n')
    return [p.strip() for p in paragraphs if len(p.strip()) > 50]

def create_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Crea chunk per RAG con overlap"""
    paragraphs = split_into_paragraphs(text)
    chunks = []
    current_chunk = ""
    chunk_id = 0
    
    for para in paragraphs:
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append({
                    "id": f"chunk_{chunk_id:05d}",
                    "text": current_chunk.strip(),
                    "hash": hashlib.md5(current_chunk.encode()).hexdigest()[:8]
                })
                chunk_id += 1
            # Mantieni overlap
            current_chunk = current_chunk[-overlap:] if len(current_chunk) > overlap else ""
            current_chunk += para + "\n\n"
    
    # Ultimo chunk
    if current_chunk:
        chunks.append({
            "id": f"chunk_{chunk_id:05d}",
            "text": current_chunk.strip(),
            "hash": hashlib.md5(current_chunk.encode()).hexdigest()[:8]
        })
    
    return chunks

def extract_chapters(text: str) -> List[Dict]:
    """Estrae i capitoli con regex"""
    # Pattern per capitoli
    chapter_pattern = r'Chapter\s+(\d+)[—\-:]?\s*([^\n]+)?'
    chapters = []
    
    matches = list(re.finditer(chapter_pattern, text, re.IGNORECASE))
    
    for i, match in enumerate(matches):
        chapter_num = match.group(1)
        chapter_title = match.group(2).strip() if match.group(2) else f"Chapter {chapter_num}"
        start_pos = match.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        
        chapter_text = text[start_pos:end_pos]
        
        chapters.append({
            "number": int(chapter_num),
            "title": chapter_title,
            "text": clean_text(chapter_text),
            "start_pos": start_pos,
            "end_pos": end_pos
        })
    
    return chapters

def generate_training_prompts(chapters: List[Dict]) -> List[Dict]:
    """Genera prompt di training in stile Quigley"""
    prompts = []
    
    # Template di domande per ogni capitolo
    question_templates = [
        "What are the main arguments presented by Carroll Quigley in this chapter?",
        "Explain the historical context discussed by Quigley in this section.",
        "What connections does Quigley make between financial systems and political power here?",
        "How does Quigley describe the role of secret societies or elite networks in this period?",
        "What is Quigley's analysis of Western civilization in this chapter?",
        "According to Quigley, what were the key factors leading to the events discussed?",
        "How does Quigley interpret the motivations of the main actors in this historical period?",
        "What evidence does Quigley present to support his thesis about hidden power structures?",
        "Explain Quigley's perspective on the relationship between banking and politics in this era.",
        "What does Quigley identify as the turning points in the period covered by this chapter?"
    ]
    
    for chapter in chapters:
        if len(chapter['text']) < 500:
            continue
            
        # Prendi un estratto rappresentativo
        summary_length = min(2000, len(chapter['text']))
        chapter_summary = chapter['text'][:summary_length]
        
        # Genera 2-3 prompt per capitolo
        for template in question_templates[:3]:
            instruction = f"""Based on Carroll Quigley's "Tragedy and Hope", specifically Chapter {chapter['number']}: "{chapter['title']}",

{template}"""
            
            response = f"""Carroll Quigley writes in Chapter {chapter['number']}:

{chapter_summary[:1500]}

[...]

This analysis reflects Quigley's broader thesis about the hidden mechanisms of historical change, as documented in his comprehensive study of Western civilization from 1895 to 1965."""
            
            prompts.append({
                "instruction": instruction,
                "input": "",
                "output": response,
                "chapter": chapter['number'],
                "title": chapter['title']
            })
    
    return prompts

def generate_quigley_style_conversations(chapters: List[Dict]) -> List[Dict]:
    """Genera conversazioni che imitano lo stile di Quigley"""
    conversations = []
    
    # Temi chiave del libro di Quigley
    themes = [
        ("the cyclical nature of civilizations", 
         "The history of Western civilization demonstrates a pattern of expansion and contraction..."),
        ("the role of financial elites in shaping history",
         "The influence of banking networks on political decisions has been systematically understated..."),
        ("the evolution of international systems",
         "The transition from the Concert of Europe to the League of Nations represents..."),
        ("the impact of the two World Wars",
         "The twentieth century wars fundamentally restructured the international order..."),
        ("the relationship between capitalism and democracy",
         "The tension between financial capitalism and popular democracy creates...")
    ]
    
    # Crea conversazioni dirette
    for i, chapter in enumerate(chapters[:15]):  # Primi 15 capitoli
        for theme, _ in themes:
            conv = {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are Carroll Quigley, historian and professor at Georgetown University. You speak with scholarly authority about the hidden mechanisms of history, financial systems, and power structures. Your seminal work 'Tragedy and Hope: A History of the World in Our Time' (1966) documents the evolution of Western civilization from 1895 to 1965. You are known for your analysis of secret societies, banking networks, and their influence on world events."
                    },
                    {
                        "role": "user",
                        "content": f"Professor Quigley, in your analysis of {theme}, what insights can you share based on your research for 'Tragedy and Hope'?"
                    },
                    {
                        "role": "assistant",
                        "content": f"Drawing from my research in Chapter {chapter['number']}, '{chapter['title']}', I would observe that {chapter['text'][:1200]}... This pattern illustrates the broader dynamics I've documented in my study of Western civilization."
                    }
                ]
            }
            conversations.append(conv)
    
    return conversations

def main():
    print("🚀 Preparazione dataset Carroll Quigley...")
    
    # Leggi il testo
    print(f"📖 Lettura {INPUT_FILE}...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_text = f.read()
    
    print(f"   Trovati {len(raw_text):,} caratteri")
    
    # Pulisci il testo
    clean_text_content = clean_text(raw_text)
    print(f"   Dopo pulizia: {len(clean_text_content):,} caratteri")
    
    # Estrai capitoli
    print("\n📚 Estrazione capitoli...")
    chapters = extract_chapters(clean_text_content)
    print(f"   Trovati {len(chapters)} capitoli")
    
    # Salva info capitoli
    chapters_info = [{"number": c["number"], "title": c["title"]} for c in chapters]
    with open(OUTPUT_DIR / "chapters.json", 'w') as f:
        json.dump(chapters_info, f, indent=2)
    
    # Crea chunk per RAG
    print("\n🔪 Creazione chunk per RAG...")
    chunks = create_chunks(clean_text_content)
    print(f"   Creati {len(chunks)} chunk")
    
    # Salva chunk
    with open(OUTPUT_DIR / "rag_chunks.json", 'w') as f:
        json.dump(chunks, f, indent=2)
    
    # Genera dataset di training
    print("\n🎯 Generazione dataset LoRA...")
    
    # Metodo 1: Prompt strutturati
    training_prompts = generate_training_prompts(chapters)
    print(f"   Generati {len(training_prompts)} prompt strutturati")
    
    with open(OUTPUT_DIR / "quigley_training_alpaca.json", 'w') as f:
        json.dump(training_prompts, f, indent=2)
    
    # Converti in JSONL (formato standard)
    with open(OUTPUT_DIR / "quigley_training_alpaca.jsonl", 'w') as f:
        for prompt in training_prompts:
            f.write(json.dumps(prompt) + '\n')
    
    # Metodo 2: Conversazioni in stile Quigley
    conversations = generate_quigley_style_conversations(chapters)
    print(f"   Generati {len(conversations)} dialoghi in stile Quigley")
    
    with open(OUTPUT_DIR / "quigley_conversations.jsonl", 'w') as f:
        for conv in conversations:
            f.write(json.dumps(conv) + '\n')
    
    # Crea anche un file di testo puro per eventuale training continuo
    print("\n📝 Salvataggio testo pulito...")
    with open(OUTPUT_DIR / "quigley_clean.txt", 'w') as f:
        f.write(clean_text_content)
    
    # Statistiche
    print("\n" + "="*50)
    print("📊 RIEPILOGO")
    print("="*50)
    print(f"Capitoli estratti: {len(chapters)}")
    print(f"Chunk RAG: {len(chunks)}")
    print(f"Esempi training Alpaca: {len(training_prompts)}")
    print(f"Conversazioni stile Quigley: {len(conversations)}")
    print(f"\nFile creati in: {OUTPUT_DIR}")
    print("  - chapters.json")
    print("  - rag_chunks.json")
    print("  - quigley_training_alpaca.json/.jsonl")
    print("  - quigley_conversations.jsonl")
    print("  - quigley_clean.txt")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
