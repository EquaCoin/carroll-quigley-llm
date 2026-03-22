#!/usr/bin/env python3
"""
Unisce più dataset Quigley in un unico file per training.

Uso:
    python merge_datasets.py \
        --inputs data/quigley_conversations.jsonl data/xortron_quigley_api_50.jsonl \
        --output data/quigley_combined_dataset.jsonl
"""

import json
import sys
import argparse
from pathlib import Path
from typing import List

def load_jsonl(file_path: Path) -> List[dict]:
    """Carica file JSONL"""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def load_json(file_path: Path) -> List[dict]:
    """Carica file JSON (lista)"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]

def load_dataset(file_path: Path) -> List[dict]:
    """Carica dataset in qualsiasi formato supportato"""
    if not file_path.exists():
        print(f"⚠️  File non trovato: {file_path}")
        return []
    
    if file_path.suffix == '.jsonl':
        return load_jsonl(file_path)
    elif file_path.suffix == '.json':
        return load_json(file_path)
    else:
        print(f"⚠️  Formato non supportato: {file_path.suffix}")
        return []

def deduplicate(dataset: List[dict]) -> List[dict]:
    """Rimuove duplicati basati sul contenuto"""
    seen = set()
    unique = []
    
    for item in dataset:
        # Crea hash del contenuto
        if 'messages' in item:
            content = json.dumps(item['messages'], sort_keys=True)
        elif 'instruction' in item:
            content = item.get('instruction', '') + item.get('output', '')
        else:
            content = json.dumps(item, sort_keys=True)
        
        if content not in seen:
            seen.add(content)
            unique.append(item)
    
    return unique

def validate_conversation(item: dict) -> bool:
    """Valida formato conversazione"""
    if 'messages' not in item:
        return False
    
    messages = item['messages']
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    
    # Verifica che ci sia almeno un messaggio utente e uno assistant
    has_user = any(m.get('role') == 'user' for m in messages)
    has_assistant = any(m.get('role') == 'assistant' for m in messages)
    
    return has_user and has_assistant

def merge_datasets(input_files: List[Path], output_file: Path, dedup: bool = True):
    """Unisce dataset e salva"""
    
    all_data = []
    stats = {}
    
    print("📂 Caricamento dataset...")
    for file_path in input_files:
        print(f"   {file_path.name}...", end=" ")
        data = load_dataset(file_path)
        
        if data:
            all_data.extend(data)
            stats[file_path.name] = len(data)
            print(f"✅ {len(data)} esempi")
        else:
            print("❌ vuoto/non trovato")
    
    if not all_data:
        print("❌ Nessun dato caricato!")
        return 1
    
    # Valida conversazioni
    print(f"\n🔍 Validazione...")
    valid_data = [item for item in all_data if validate_conversation(item)]
    invalid = len(all_data) - len(valid_data)
    print(f"   Valide: {len(valid_data)}")
    if invalid:
        print(f"   Scartate: {invalid}")
    
    # Deduplica
    if dedup:
        print(f"\n🔄 Deduplicazione...")
        before = len(valid_data)
        valid_data = deduplicate(valid_data)
        after = len(valid_data)
        print(f"   Rimossi {before - after} duplicati")
        print(f"   Unici: {after}")
    
    # Shuffle per randomizzare ordine
    import random
    random.seed(42)
    random.shuffle(valid_data)
    
    # Salva
    print(f"\n💾 Salvataggio in {output_file}...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        for item in valid_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Statistiche finali
    print("\n" + "=" * 60)
    print("📊 RIEPILOGO DATASET COMBINATO")
    print("=" * 60)
    print("\nFonti:")
    for name, count in stats.items():
        print(f"   {name}: {count}")
    print(f"\nTotale combinato: {len(valid_data)} conversazioni")
    print(f"File salvato: {output_file}")
    
    # Mostra esempio
    if valid_data:
        print("\n📝 Esempio casuale:")
        print("-" * 60)
        example = random.choice(valid_data)
        for msg in example['messages']:
            print(f"[{msg['role'].upper()}]")
            content = msg['content'][:200] + "..." if len(msg['content']) > 200 else msg['content']
            print(content)
            print()
    
    return 0

def main():
    parser = argparse.ArgumentParser(description="Unisce dataset Quigley")
    parser.add_argument(
        "--inputs", "-i",
        nargs="+",
        required=True,
        help="File input da unire"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="/home/aintel/quigley_training/data/quigley_combined_dataset.jsonl",
        help="File output"
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disabilita deduplicazione"
    )
    
    args = parser.parse_args()
    
    input_files = [Path(p) for p in args.inputs]
    output_file = Path(args.output)
    
    return merge_datasets(input_files, output_file, dedup=not args.no_dedup)

if __name__ == "__main__":
    sys.exit(main())
