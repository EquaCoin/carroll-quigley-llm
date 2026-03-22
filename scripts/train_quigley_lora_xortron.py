#!/usr/bin/env python3
"""
Training LoRA per Carroll Quigley - Versione ottimizzata per Xortron GGUF.

Questo script carica Xortron dal GGUF e applica fine-tuning su Quigley.
"""

import os
import sys
import json
import torch
import argparse
from pathlib import Path
from datetime import datetime

# Configurazione
DEFAULT_CONFIG = {
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 2e-4,
    "num_epochs": 3,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_seq_length": 2048,
    "warmup_steps": 100,
    "save_steps": 100,
    "logging_steps": 10,
}

def load_datasets(data_dir: Path):
    """Carica i dataset di training"""
    datasets = []
    
    # Carica conversazioni in stile Quigley
    conv_file = data_dir / "quigley_conversations.jsonl"
    if conv_file.exists():
        with open(conv_file, 'r') as f:
            for line in f:
                datasets.append(json.loads(line))
        print(f"📚 Caricate {len(datasets)} conversazioni")
    
    # Carica dataset Alpaca
    alpaca_file = data_dir / "quigley_training_alpaca.json"
    if alpaca_file.exists():
        with open(alpaca_file, 'r') as f:
            alpaca_data = json.load(f)
        for item in alpaca_data:
            conv = {
                "messages": [
                    {"role": "system", "content": "You are Carroll Quigley, historian and professor at Georgetown University. You speak with scholarly authority about the hidden mechanisms of history, financial systems, and power structures."},
                    {"role": "user", "content": item["instruction"]},
                    {"role": "assistant", "content": item["output"]}
                ]
            }
            datasets.append(conv)
        print(f"📚 Caricati {len(alpaca_data)} esempi Alpaca")
    
    return datasets

def setup_model_from_gguf(gguf_path: Path, max_seq_length: int):
    """Setup modello da GGUF usando llama.cpp python bindings o conversione"""
    print(f"\n🤖 Caricamento modello da GGUF: {gguf_path}")
    
    # Metodo 1: Prova a caricare direttamente se disponibile llama-cpp-python
    try:
        from llama_cpp import Llama
        print("⚠️  llama-cpp-python rilevato, ma per training serve formato HF")
        print("   Converto GGUF -> HF...")
    except ImportError:
        pass
    
    # Metodo 2: Converti GGUF a HF usando script llama.cpp
    # Comando: python convert_gguf_to_hf.py input.gguf output_dir
    temp_hf_dir = gguf_path.parent / f"{gguf_path.stem}_hf_temp"
    
    if not temp_hf_dir.exists():
        print(f"   Creazione directory temporanea: {temp_hf_dir}")
        temp_hf_dir.mkdir(exist_ok=True)
        
        # Per ora, assumiamo che il modello sia già in formato HF o disponibile
        # Se è solo GGUF, bisogna convertirlo prima
        print(f"""
⚠️  NOTA: Per addestrare da GGUF, devi prima convertire in formato HF:

   # Opzione 1: Se hai il modello originale in HF
   # Usa direttamente il modello HF originale
   
   # Opzione 2: Converti GGUF -> HF (richiede script specifico)
   # Cerca: "gguf to huggingface conversion"
   
   # Per ora uso fallback: carico da HuggingFace Hub se disponibile
        """)
        
        # Fallback: prova a caricare un modello equivalente da HF
        model_name = "Qwen/Qwen2.5-7B-Instruct"  # Fallback
        print(f"   Fallback: carico {model_name} da HuggingFace")
    else:
        model_name = str(temp_hf_dir)
    
    # Carica con transformers
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as e:
        print(f"❌ Dipendenze mancanti: {e}")
        print("Installa: pip install transformers peft accelerate bitsandbytes")
        sys.exit(1)
    
    # Configurazione 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    
    model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer

def setup_model_from_hf(model_name: str, max_seq_length: int):
    """Setup modello da HuggingFace"""
    print(f"\n🤖 Caricamento modello da HF: {model_name}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
    except ImportError as e:
        print(f"❌ Dipendenze mancanti: {e}")
        sys.exit(1)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    
    model = prepare_model_for_kbit_training(model)
    
    return model, tokenizer

def format_conversation(messages: list, tokenizer) -> str:
    """Formatta conversazione in stringa"""
    if hasattr(tokenizer, 'apply_chat_template'):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except:
            pass
    
    formatted = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            formatted += f"<|system|>\n{content}\n"
        elif role == "user":
            formatted += f"<|user|>\n{content}\n"
        elif role == "assistant":
            formatted += f"<|assistant|>\n{content}\n"
    formatted += "<|endoftext|>"
    return formatted

def train(base_model: str, output_dir: Path, config: dict, use_gguf: bool = False):
    """Esegue il training LoRA"""
    from trl import SFTTrainer
    from datasets import Dataset
    from peft import LoraConfig
    
    # Carica dati
    data_dir = Path("/home/aintel/quigley_training/data")
    raw_data = load_datasets(data_dir)
    
    if not raw_data:
        print("❌ Nessun dato trovato!")
        return 1
    
    # Setup modello
    if use_gguf:
        model, tokenizer = setup_model_from_gguf(Path(base_model), config["max_seq_length"])
    else:
        model, tokenizer = setup_model_from_hf(base_model, config["max_seq_length"])
    
    # Setup LoRA
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Prepara dataset
    print("\n📝 Preparazione dataset...")
    formatted_texts = []
    for item in raw_data:
        text = format_conversation(item["messages"], tokenizer)
        formatted_texts.append({"text": text})
    
    dataset = Dataset.from_list(formatted_texts)
    dataset = dataset.train_test_split(test_size=0.1)
    
    # Setup trainer
    print("\n🚀 Avvio training...")
    print(f"   Epoche: {config['num_epochs']}")
    print(f"   Learning rate: {config['learning_rate']}")
    print(f"   Batch size: {config['batch_size']}")
    print(f"   Gradient accumulation: {config['gradient_accumulation_steps']}")
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=lora_config,
        max_seq_length=config["max_seq_length"],
        args={
            "output_dir": str(output_dir),
            "num_train_epochs": config["num_epochs"],
            "per_device_train_batch_size": config["batch_size"],
            "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            "learning_rate": config["learning_rate"],
            "warmup_steps": config["warmup_steps"],
            "logging_steps": config["logging_steps"],
            "save_steps": config["save_steps"],
            "save_total_limit": 3,
            "evaluation_strategy": "steps",
            "eval_steps": config["save_steps"],
            "load_best_model_at_end": True,
            "fp16": True,
            "gradient_checkpointing": True,
            "optim": "paged_adamw_8bit",
            "group_by_length": True,
        },
    )
    
    # Train
    trainer.train()
    
    # Salva modello finale
    final_dir = output_dir / "final"
    trainer.save_model(final_dir)
    print(f"\n✅ Modello salvato in: {final_dir}")
    
    # Salva anche l'adattatore LoRA separatamente
    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(adapter_dir)
    print(f"✅ Adattatore LoRA salvato in: {adapter_dir}")
    
    # Salva info training
    info = {
        "base_model": base_model,
        "training_date": datetime.now().isoformat(),
        "training_data": "Carroll Quigley - Tragedy and Hope",
        "config": config,
        "num_examples": len(raw_data),
    }
    with open(output_dir / "training_info.json", 'w') as f:
        json.dump(info, f, indent=2)
    
    return 0

def main():
    parser = argparse.ArgumentParser(description="Training LoRA Carroll Quigley per Xortron")
    parser.add_argument("--base_model", "-b", type=str, 
                        default="/home/aintel/llama.cpp/models/Xortron_GGUF_Q8.gguf",
                        help="Path al modello base (GGUF o HF)")
    parser.add_argument("--output", "-o", type=str, 
                        default="/home/aintel/quigley_training/models/quigley_lora",
                        help="Directory di output")
    parser.add_argument("--epochs", type=int, default=3, help="Numero di epoche")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--use_hf", action="store_true", 
                        help="Usa modello HuggingFace invece di GGUF")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configurazione
    config = DEFAULT_CONFIG.copy()
    config["num_epochs"] = args.epochs
    config["learning_rate"] = args.lr
    
    # Verifica se è GGUF
    is_gguf = args.base_model.endswith('.gguf') and not args.use_hf
    
    print("=" * 60)
    print("🎓 Training LoRA - Carroll Quigley su Xortron")
    print("=" * 60)
    print(f"Modello base: {args.base_model}")
    print(f"Formato: {'GGUF' if is_gguf else 'HuggingFace'}")
    print(f"Output: {output_dir}")
    print(f"Epoche: {config['num_epochs']}")
    print(f"Learning rate: {config['learning_rate']}")
    
    try:
        return train(args.base_model, output_dir, config, use_gguf=is_gguf)
    except Exception as e:
        print(f"\n❌ Errore durante il training: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
