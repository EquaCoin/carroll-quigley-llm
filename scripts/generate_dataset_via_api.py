#!/usr/bin/env python3
"""
Genera dataset Quigley usando Xortron via llama-server API.

Questo script:
1. Si connette a llama-server in esecuzione
2. Per ogni chunk di "Tragedy and Hope", chiama l'API
3. Genera conversazioni in stile Quigley
4. Salva il dataset

Uso:
    # 1. Avvia llama-server in un terminale:
    llama-server -m Xortron_GGUF_Q8.gguf --port 8080
    
    # 2. In un altro terminale, esegui:
    python generate_dataset_via_api.py \
        --server http://localhost:8080 \
        --chunks data/rag_chunks.json \
        --output data/xortron_quigley_api.jsonl
"""

import json
import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict
import random
import requests

# Configurazione
DEFAULT_SYSTEM_PROMPT = """You are Carroll Quigley (1910-1977), American historian and professor at Georgetown University. 

Your seminal work "Tragedy and Hope: A History of the World in Our Time" (1966) documents Western civilization from 1895 to 1965. Speak with scholarly authority about history, financial systems, and power structures.

When responding:
1. Draw from your deep knowledge of Western civilization
2. Reference specific historical events and their interconnections
3. Maintain your characteristic analytical tone
4. Connect micro-events to macro-historical patterns"""

GENERATION_PROMPTS = {
    "qa": """Based on the following excerpt from "Tragedy and Hope", generate a question that a student might ask Professor Quigley in a graduate seminar, and then provide Quigley's detailed, scholarly answer.

EXCERPT:
{chunk}

Format your response EXACTLY as:
QUESTION: [the student's question]
ANSWER: [Quigley's detailed response]

The answer should reflect Quigley's analytical style, historical depth, and scholarly authority. Cite specific elements from the excerpt.""",

    "analysis": """As Carroll Quigley analyzing this passage from your book "Tragedy and Hope":

PASSAGE:
{chunk}

Provide your analysis addressing:
1. Historical context and significance
2. Key actors and their motivations  
3. How this illustrates broader historical patterns
4. Connections to hidden power structures

Write as if addressing graduate students at Georgetown University.""",

    "lecture": """You are Professor Quigley at Georgetown University. A student asks about this passage from your book:

{chunk}

Provide your response in your characteristic lecture style, explaining the historical significance and broader implications.""",

    "synthesis": """A student asks: "Professor Quigley, how does this passage from Chapter {chapter} relate to your broader thesis about the evolution of Western civilization?"

PASSAGE:
{chunk}

Provide your comprehensive response, connecting this specific event to larger historical patterns you've documented in "Tragedy and Hope".""",
}

class LlamaServerClient:
    """Client per llama-server HTTP API"""
    
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url.rstrip('/')
        self.chat_url = f"{self.base_url}/v1/chat/completions"
        
    def check_connection(self) -> bool:
        """Verifica che il server sia attivo"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except:
            try:
                # Prova endpoint modelli
                response = requests.get(f"{self.base_url}/v1/models", timeout=5)
                return response.status_code == 200
            except:
                return False
    
    def generate(self, messages: List[Dict], max_tokens: int = 1024, 
                 temperature: float = 0.7) -> str:
        """Genera risposta via API"""
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "stream": False,
        }
        
        try:
            response = requests.post(
                self.chat_url,
                json=payload,
                timeout=120  # 2 minuti timeout
            )
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content']
        except requests.exceptions.Timeout:
            print("⚠️  Timeout! Il modello sta impiegando troppo tempo.")
            return ""
        except Exception as e:
            print(f"❌ Errore API: {e}")
            return ""

def load_chunks(chunks_file: Path) -> List[Dict]:
    """Carica i chunk RAG"""
    with open(chunks_file, 'r') as f:
        return json.load(f)

def parse_qa_response(response: str) -> Dict:
    """Estrae domanda e risposta"""
    question = ""
    answer = response
    
    if "QUESTION:" in response and "ANSWER:" in response:
        parts = response.split("ANSWER:", 1)
        question_part = parts[0].replace("QUESTION:", "").strip()
        answer = parts[1].strip()
        question = question_part
    
    return {"question": question, "answer": answer}

def generate_conversation(client, chunk: Dict, gen_type: str, chapter_num: int = 1) -> Dict:
    """Genera una conversazione da un chunk"""
    
    prompt_template = GENERATION_PROMPTS[gen_type]
    prompt = prompt_template.format(chunk=chunk['text'][:1500], chapter=chapter_num)
    
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]
    
    # Genera
    response = client.generate(messages, max_tokens=1200, temperature=0.7)
    
    if not response:
        return None
    
    # Costruisci conversazione
    if gen_type == "qa":
        parsed = parse_qa_response(response)
        conversation = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": parsed["question"] or "Professor Quigley, could you explain this historical passage?"},
                {"role": "assistant", "content": parsed["answer"] or response}
            ],
            "source_chunk": chunk['id'],
            "generation_type": gen_type,
        }
    else:
        conversation = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Professor, could you analyze this passage from your book? [Reference: {chunk['id']}]"},
                {"role": "assistant", "content": response}
            ],
            "source_chunk": chunk['id'],
            "generation_type": gen_type,
        }
    
    return conversation

def main():
    parser = argparse.ArgumentParser(
        description="Genera dataset Quigley usando Xortron via API"
    )
    parser.add_argument(
        "--server", "-s",
        type=str,
        default="http://localhost:8080",
        help="URL llama-server"
    )
    parser.add_argument(
        "--chunks", "-c",
        type=str,
        default="/home/aintel/quigley_training/data/rag_chunks.json",
        help="Path ai chunk RAG"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="/home/aintel/quigley_training/data/xortron_quigley_api.jsonl",
        help="Output dataset"
    )
    parser.add_argument(
        "--num_samples", "-n",
        type=int,
        default=50,
        help="Numero di conversazioni da generare"
    )
    parser.add_argument(
        "--delay", "-d",
        type=float,
        default=2.0,
        help="Delay tra richieste (secondi)"
    )
    parser.add_argument(
        "--test", 
        action="store_true",
        help="Modalità test: genera solo 3 esempi"
    )
    
    args = parser.parse_args()
    
    chunks_file = Path(args.chunks)
    output_file = Path(args.output)
    
    # Verifica file chunks
    if not chunks_file.exists():
        print(f"❌ Chunks non trovati: {chunks_file}")
        return 1
    
    # Modalità test
    if args.test:
        print("🧪 MODALITÀ TEST - Genero solo 3 esempi")
        args.num_samples = 3
    
    print("=" * 70)
    print("🎓 Generazione Dataset Quigley via Xortron API")
    print("=" * 70)
    
    # Setup client
    client = LlamaServerClient(args.server)
    
    # Verifica connessione
    print(f"\n🔌 Connessione a {args.server}...")
    if not client.check_connection():
        print("❌ llama-server non raggiungibile!")
        print(f"\n   Assicurati di aver avviato llama-server:")
        print(f"   llama-server -m Xortron_GGUF_Q8.gguf --port 8080")
        return 1
    
    print("✅ Connesso a llama-server!")
    
    # Carica chunks
    print(f"\n📂 Caricamento chunks...")
    all_chunks = load_chunks(chunks_file)
    print(f"   Trovati {len(all_chunks)} chunk")
    
    # Seleziona chunk casuali
    random.seed(42)
    selected_chunks = random.sample(all_chunks, min(args.num_samples, len(all_chunks)))
    
    print(f"\n🚀 Generazione {args.num_samples} conversazioni...")
    print(f"   Delay tra richieste: {args.delay}s")
    print(f"   Tempo stimato: ~{args.num_samples * (args.delay + 30) / 60:.1f} minuti")
    print("")
    
    conversations = []
    gen_types = ["qa", "analysis", "lecture", "synthesis"]
    
    for i, chunk in enumerate(selected_chunks, 1):
        gen_type = random.choice(gen_types)
        chapter_num = random.randint(1, 30)
        
        print(f"[{i}/{args.num_samples}] Tipo '{gen_type}' | Chunk {chunk['id']}...", end=" ", flush=True)
        
        try:
            conversation = generate_conversation(client, chunk, gen_type, chapter_num)
            
            if conversation:
                conversations.append(conversation)
                print("✅")
                
                # Salva progressivamente
                with open(output_file, 'w') as f:
                    for conv in conversations:
                        f.write(json.dumps(conv) + '\n')
            else:
                print("❌ (vuoto)")
                
        except Exception as e:
            print(f"❌ Errore: {e}")
            continue
        
        # Delay tra richieste
        if i < len(selected_chunks):
            time.sleep(args.delay)
    
    # Statistiche finali
    print("\n" + "=" * 70)
    print("✅ Generazione Completata!")
    print("=" * 70)
    print(f"\n📊 Risultati:")
    print(f"   Conversazioni generate: {len(conversations)}")
    print(f"   File salvato: {output_file}")
    
    # Mostra esempio
    if conversations:
        print(f"\n📝 Esempio di conversazione:")
        print("-" * 70)
        example = conversations[0]
        for msg in example['messages']:
            print(f"[{msg['role'].upper()}]")
            content = msg['content'][:400] + "..." if len(msg['content']) > 400 else msg['content']
            print(content)
            print()
    
    print(f"\n💡 Prossimi passi:")
    print(f"   1. Review: less {output_file}")
    print(f"   2. Training: python scripts/train_quigley_lora.py --data {output_file}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
