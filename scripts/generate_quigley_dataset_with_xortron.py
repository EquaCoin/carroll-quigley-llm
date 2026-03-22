#!/usr/bin/env python3
"""
Genera dataset Quigley usando Xortron stesso.

Approccio: Dataset Enrichment / Auto-Training
- Carica Xortron GGUF
- Per ogni chunk di "Tragedy and Hope", genera domande e risposte
- Crea conversazioni in stile Quigley
- Salva dataset pronto per training o uso diretto

Uso:
    python generate_quigley_dataset_with_xortron.py \
        --xortron /home/aintel/llama.cpp/models/Xortron_GGUF_Q8.gguf \
        --chunks data/rag_chunks.json \
        --output data/xortron_quigley_dataset.jsonl
"""

import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict
import random

# Configurazione
DEFAULT_SYSTEM_PROMPT = """You are Carroll Quigley (1910-1977), American historian and professor at Georgetown University. 

Your seminal work "Tragedy and Hope: A History of the World in Our Time" (1966) documents Western civilization from 1895 to 1965. Speak with scholarly authority about history, financial systems, and power structures."""

GENERATION_PROMPTS = {
    "qa": """Based on the following excerpt from "Tragedy and Hope", generate a question that a student might ask Professor Quigley, and then provide Quigley's detailed answer.

EXCERPT:
{chunk}

Format your response as:
QUESTION: [the student's question]
ANSWER: [Quigley's detailed response citing the excerpt]

Make the answer reflect Quigley's analytical style, historical depth, and scholarly authority.""",

    "analysis": """As Carroll Quigley, analyze the following historical passage from your book "Tragedy and Hope". 

PASSAGE:
{chunk}

Provide your analysis covering:
1. The historical context
2. The key actors and their motivations  
3. The broader patterns this illustrates
4. Connections to your theories about hidden power structures

Write as if addressing a graduate seminar at Georgetown.""",

    "lecture": """You are giving a lecture at Georgetown University based on this excerpt from "Tragedy and Hope":

{chunk}

Begin with: "In my analysis of this period..."
Then explain the significance of these events, their causes, and their consequences for the development of Western civilization.
Conclude with how this illustrates broader historical patterns you've documented.""",

    "synthesis": """A student asks: "Professor Quigley, how does this passage from your book relate to your broader thesis about the Anglo-American Establishment?"

PASSAGE:
{chunk}

Provide your response, explaining:
- The specific events described
- Their connection to larger networks of power
- How this exemplifies hidden mechanisms of historical change
- Why understanding this matters for comprehending modern history""",
}

def load_chunks(chunks_file: Path) -> List[Dict]:
    """Carica i chunk RAG"""
    with open(chunks_file, 'r') as f:
        return json.load(f)

def setup_xortron(xortron_path: Path, n_ctx: int = 4096):
    """Setup modello Xortron via llama.cpp"""
    try:
        from llama_cpp import Llama
    except ImportError:
        print("❌ llama-cpp-python non installato")
        print("Installa: pip install llama-cpp-python")
        sys.exit(1)
    
    print(f"🤖 Caricamento Xortron: {xortron_path}")
    print(f"   Questo potrebbe richiedere alcuni minuti...")
    
    model = Llama(
        model_path=str(xortron_path),
        n_ctx=n_ctx,
        n_threads=4,
        verbose=False,
    )
    
    print(f"✅ Xortron caricato!")
    print(f"   Context: {n_ctx} tokens")
    print(f"   Model size: ~24GB (Q8)")
    
    return model

def generate_with_xortron(
    model, 
    prompt: str, 
    max_tokens: int = 1024,
    temperature: float = 0.7,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
) -> str:
    """Genera testo con Xortron"""
    
    full_prompt = f"{system_prompt}\n\n{prompt}\n\n"
    
    output = model(
        full_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        stop=["<|im_end|>", "<|endoftext|>", "Human:", "User:"],
    )
    
    return output['choices'][0]['text'].strip()

def parse_qa_response(response: str) -> Dict:
    """Estrae domanda e risposta dalla risposta del modello"""
    question = ""
    answer = response
    
    if "QUESTION:" in response and "ANSWER:" in response:
        parts = response.split("ANSWER:", 1)
        question_part = parts[0].replace("QUESTION:", "").strip()
        answer = parts[1].strip()
        question = question_part
    
    return {"question": question, "answer": answer}

def generate_conversation(
    model,
    chunk: Dict,
    gen_type: str = "qa"
) -> Dict:
    """Genera una conversazione da un chunk"""
    
    prompt_template = GENERATION_PROMPTS[gen_type]
    prompt = prompt_template.format(chunk=chunk['text'][:1500])  # Limita lunghezza
    
    # Genera risposta
    response = generate_with_xortron(model, prompt)
    
    # Costruisci conversazione
    if gen_type == "qa":
        parsed = parse_qa_response(response)
        conversation = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": parsed["question"] or f"Professor Quigley, what can you tell us about this passage from your book?"},
                {"role": "assistant", "content": parsed["answer"]}
            ],
            "source_chunk": chunk['id'],
            "generation_type": gen_type,
        }
    else:
        # Per altri tipi, crea una domanda generica
        conversation = {
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Professor, could you discuss the historical significance of this period documented in your book? [Reference: {chunk['id']}]"},
                {"role": "assistant", "content": response}
            ],
            "source_chunk": chunk['id'],
            "generation_type": gen_type,
        }
    
    return conversation

def main():
    parser = argparse.ArgumentParser(
        description="Genera dataset Quigley usando Xortron"
    )
    parser.add_argument(
        "--xortron", "-x",
        type=str,
        default="/home/aintel/llama.cpp/models/Xortron_GGUF_Q8.gguf",
        help="Path al modello Xortron GGUF"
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
        default="/home/aintel/quigley_training/data/xortron_quigley_dataset.jsonl",
        help="Output dataset"
    )
    parser.add_argument(
        "--num_samples", "-n",
        type=int,
        default=100,
        help="Numero di conversazioni da generare"
    )
    parser.add_argument(
        "--gen_type", "-t",
        type=str,
        default="mixed",
        choices=["qa", "analysis", "lecture", "synthesis", "mixed"],
        help="Tipo di generazione"
    )
    parser.add_argument(
        "--test", 
        action="store_true",
        help="Modalità test: genera solo 3 esempi"
    )
    
    args = parser.parse_args()
    
    xortron_path = Path(args.xortron)
    chunks_file = Path(args.chunks)
    output_file = Path(args.output)
    
    # Verifica file
    if not xortron_path.exists():
        print(f"❌ Xortron non trovato: {xortron_path}")
        return 1
    
    if not chunks_file.exists():
        print(f"❌ Chunks non trovati: {chunks_file}")
        return 1
    
    # Modalità test
    if args.test:
        print("🧪 MODALITÀ TEST - Genero solo 3 esempi")
        args.num_samples = 3
    
    print("=" * 70)
    print("🎓 Generazione Dataset Quigley con Xortron")
    print("=" * 70)
    print(f"\n📥 Input:")
    print(f"   Xortron: {xortron_path}")
    print(f"   Chunks: {chunks_file}")
    print(f"\n📤 Output:")
    print(f"   Dataset: {output_file}")
    print(f"   Campioni: {args.num_samples}")
    print(f"   Tipo: {args.gen_type}")
    
    # Carica chunks
    print(f"\n📂 Caricamento chunks...")
    all_chunks = load_chunks(chunks_file)
    print(f"   Trovati {len(all_chunks)} chunk")
    
    # Seleziona chunk casuali
    random.seed(42)
    selected_chunks = random.sample(all_chunks, min(args.num_samples, len(all_chunks)))
    
    # Setup Xortron
    print("")
    model = setup_xortron(xortron_path)
    
    # Genera conversazioni
    print(f"\n🚀 Generazione {args.num_samples} conversazioni...")
    print(f"   (Questo richiederà tempo: ~30-60 secondi per conversazione)")
    print("")
    
    conversations = []
    gen_types = ["qa", "analysis", "lecture", "synthesis"] if args.gen_type == "mixed" else [args.gen_type]
    
    for i, chunk in enumerate(selected_chunks, 1):
        gen_type = random.choice(gen_types)
        
        print(f"[{i}/{args.num_samples}] Generando conversazione tipo '{gen_type}' da chunk {chunk['id']}...", end=" ")
        
        try:
            conversation = generate_conversation(model, chunk, gen_type)
            conversations.append(conversation)
            print("✅")
            
            # Salva progressivamente
            if i % 10 == 0 or i == len(selected_chunks):
                with open(output_file, 'w') as f:
                    for conv in conversations:
                        f.write(json.dumps(conv) + '\n')
                print(f"   💾 Salvate {len(conversations)} conversazioni")
                
        except Exception as e:
            print(f"❌ Errore: {e}")
            continue
    
    # Statistiche finali
    print("\n" + "=" * 70)
    print("✅ Generazione Completata!")
    print("=" * 70)
    print(f"\n📊 Risultati:")
    print(f"   Conversazioni generate: {len(conversations)}")
    print(f"   File salvato: {output_file}")
    
    # Mostra esempio
    if conversations:
        print(f"\n📝 Esempio di conversazione generata:")
        print("-" * 70)
        example = conversations[0]
        for msg in example['messages']:
            print(f"[{msg['role'].upper()}]")
            print(msg['content'][:300] + "..." if len(msg['content']) > 300 else msg['content'])
            print()
    
    print(f"\n💡 Prossimi passi:")
    print(f"   1. Review il dataset: less {output_file}")
    print(f"   2. Usa per training: python scripts/train_quigley_lora.py --data {output_file}")
    print(f"   3. O semplicemente usalo come dataset di riferimento")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
