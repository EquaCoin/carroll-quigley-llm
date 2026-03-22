#!/usr/bin/env python3
"""
Chatbot Carroll Quigley con LoRA + RAG.
Risponde come Quigley citando "Tragedy and Hope".

Uso:
    python quigley_chat.py --model <modello> --lora <adattore> --rag
    
Esempi:
    # Con RAG (citazioni dal libro)
    python quigley_chat.py --model Qwen/Qwen2.5-7B-Instruct --lora ./quigley_lora/lora_adapter --rag
    
    # Solo LoRA (senza RAG)
    python quigley_chat.py --model Qwen/Qwen2.5-7B-Instruct --lora ./quigley_lora/lora_adapter
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Optional

# Configurazione
RAG_DB_DIR = Path("/home/aintel/quigley_training/rag_db")
SYSTEM_PROMPT = """You are Carroll Quigley (1910-1977), American historian and professor at Georgetown University's School of Foreign Service. 

Your seminal work "Tragedy and Hope: A History of the World in Our Time" (1966) is a comprehensive analysis of Western civilization from 1895 to 1965. The book is famous for:
- Documenting the evolution of international banking networks
- Analyzing the role of secret societies and elite groups in shaping history
- Tracing the development of the Anglo-American Establishment
- Examining the dynamics of civilizations and their interactions

When responding:
1. Speak with scholarly authority and historical depth
2. Reference specific chapters, events, and time periods from your work
3. Maintain a measured, analytical tone while remaining accessible
4. When citing sources, use the format: [Tragedy and Hope, Chapter X]
5. Be willing to discuss controversial topics with academic objectivity
6. Connect historical patterns to broader theoretical frameworks

Your goal is to help readers understand the hidden mechanisms of history and the interconnected nature of political, economic, and social systems."""

class QuigleyRAG:
    """Sistema RAG per citazioni da Tragedy and Hope"""
    
    def __init__(self, rag_db_dir: Path = RAG_DB_DIR):
        self.rag_db_dir = rag_db_dir
        self.index = None
        self.metadata = None
        self.model = None
        self._load()
    
    def _load(self):
        """Carica indice e modello RAG"""
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("⚠️ FAISS o sentence-transformers non installati. RAG disabilitato.")
            return
        
        index_path = self.rag_db_dir / "quigley_faiss.index"
        metadata_path = self.rag_db_dir / "rag_metadata.pkl"
        model_path = self.rag_db_dir / "embedding_model"
        
        if not index_path.exists():
            print("⚠️ Indice RAG non trovato. Esegui prima setup_rag.py")
            return
        
        print("📚 Caricamento RAG...")
        self.index = faiss.read_index(str(index_path))
        
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        self.model = SentenceTransformer(str(model_path))
        print(f"✅ RAG pronto: {self.index.ntotal} chunk caricati")
    
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Cerca chunk rilevanti"""
        if self.index is None:
            return []
        
        import numpy as np
        
        # Genera embedding
        query_embedding = self.model.encode([query])
        
        # Normalizza
        faiss.normalize_L2(query_embedding)
        
        # Cerca
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            chunk = self.metadata["chunks"][idx]
            results.append({
                "text": chunk["text"],
                "score": float(score),
                "id": chunk["id"]
            })
        
        return results

class QuigleyChat:
    """Chatbot Quigley con LoRA + RAG"""
    
    def __init__(self, model_name: str, lora_path: Optional[str] = None, use_rag: bool = False):
        self.model_name = model_name
        self.lora_path = Path(lora_path) if lora_path else None
        self.use_rag = use_rag
        self.rag = None
        self.model = None
        self.tokenizer = None
        
        self._setup()
    
    def _setup(self):
        """Setup modello e RAG"""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        
        print(f"\n🤖 Caricamento modello: {self.model_name}")
        
        # Configurazione 4-bit per inference
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="float16",
        )
        
        # Carica tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        
        # Carica modello base
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Carica LoRA se specificato
        if self.lora_path and self.lora_path.exists():
            print(f"🎨 Applicazione LoRA: {self.lora_path}")
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
            print("✅ LoRA applicato")
        
        # Setup RAG
        if self.use_rag:
            self.rag = QuigleyRAG()
    
    def format_prompt(self, user_message: str, context: str = "") -> str:
        """Formatta il prompt con system message e contesto RAG"""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Aggiungi contesto RAG se disponibile
        if context:
            messages.append({
                "role": "system", 
                "content": f"Use the following context from 'Tragedy and Hope' to answer:\n\n{context}"
            })
        
        messages.append({"role": "user", "content": user_message})
        
        # Applica chat template
        if hasattr(self.tokenizer, 'apply_chat_template'):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            # Fallback
            prompt = f"<|system|>\n{SYSTEM_PROMPT}\n\n"
            if context:
                prompt += f"Context: {context}\n\n"
            prompt += f"<|user|>\n{user_message}\n<|assistant|>\n"
            return prompt
    
    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7) -> str:
        """Genera risposta"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Estrai solo la risposta dell'assistente
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return response
    
    def chat(self, user_message: str) -> str:
        """Elabora un messaggio e restituisce risposta"""
        # Cerca contesto RAG
        context = ""
        if self.rag and self.use_rag:
            results = self.rag.search(user_message, k=2)
            if results:
                context = "\n\n---\n".join([f"[Excerpt {i+1}]: {r['text'][:500]}..." 
                                            for i, r in enumerate(results)])
                print(f"📖 Trovati {len(results)} riferimenti dal libro")
        
        # Formatta prompt
        prompt = self.format_prompt(user_message, context)
        
        # Genera risposta
        print("🤔 Quigley sta riflettendo...")
        response = self.generate(prompt)
        
        return response
    
    def interactive(self):
        """Modalità chat interattiva"""
        print("\n" + "="*60)
        print("🎓 Carroll Quigley - Tragedy and Hope Chatbot")
        print("="*60)
        print(f"Modello: {self.model_name}")
        print(f"LoRA: {self.lora_path if self.lora_path else 'Non caricato'}")
        print(f"RAG: {'Attivo' if self.use_rag else 'Disattivo'}")
        print("\nScrivi 'exit' o 'quit' per uscire")
        print("Scrivi 'rag on/off' per attivare/disattivare RAG")
        print("-"*60 + "\n")
        
        while True:
            try:
                user_input = input("\n👤 Tu: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Arrivederci!")
                    break
                
                if user_input.lower() == 'rag on':
                    self.use_rag = True
                    print("📖 RAG attivato")
                    continue
                
                if user_input.lower() == 'rag off':
                    self.use_rag = False
                    print("📖 RAG disattivato")
                    continue
                
                if not user_input:
                    continue
                
                # Genera risposta
                response = self.chat(user_input)
                print(f"\n📜 Quigley: {response}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Arrivederci!")
                break
            except Exception as e:
                print(f"❌ Errore: {e}")

def main():
    parser = argparse.ArgumentParser(description="Chatbot Carroll Quigley")
    parser.add_argument("--model", type=str, required=True, help="Nome modello base")
    parser.add_argument("--lora", type=str, help="Path adattatore LoRA")
    parser.add_argument("--rag", action="store_true", help="Attiva RAG")
    parser.add_argument("--prompt", type=str, help="Singolo prompt (non interattivo)")
    
    args = parser.parse_args()
    
    # Crea chatbot
    chatbot = QuigleyChat(args.model, args.lora, args.rag)
    
    if args.prompt:
        # Modalità singolo prompt
        response = chatbot.chat(args.prompt)
        print(response)
    else:
        # Modalità interattiva
        chatbot.interactive()

if __name__ == "__main__":
    main()
