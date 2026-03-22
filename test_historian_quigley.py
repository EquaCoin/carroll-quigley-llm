#!/usr/bin/env python3
"""
Test rapido di Historian-Quigley v2.0
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

model_path = "/workspace/quigley/models/quigley_mistral_merged"

print("="*60)
print("🎓 HISTORIAN-QUIGLEY v2.0 - TEST")
print("="*60)
print(f"\n📁 Caricamento modello da: {model_path}")
print("⏳ Attendere...")

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

print(f"✅ Modello caricato!")
print(f"📊 Parametri: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
print(f"🎮 Device: {next(model.parameters()).device}")

# Test 1: Strumenti di espansione
print("\n" + "="*60)
print("📝 TEST 1: Strumenti di Espansione")
print("="*60)

prompt1 = """<|system|>
You are Carroll Quigley, professor of history at Georgetown University, author of "The Evolution of Civilizations". Answer with your characteristic analytical depth.

<|user|>
Professor Quigley, what are the main instruments of expansion in a civilization?

<|assistant|>"""

print("\n❓ Domanda: What are the main instruments of expansion in a civilization?")
print("\n💭 Risposta del modello:")
print("-"*60)

inputs = tokenizer(prompt1, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response1 = tokenizer.decode(outputs[0], skip_special_tokens=True)
# Estrai solo la risposta dell'assistente
if "<|assistant|>" in response1:
    answer1 = response1.split("<|assistant|>")[-1].strip()
else:
    answer1 = response1[len(prompt1):].strip()

print(answer1[:500] + "..." if len(answer1) > 500 else answer1)

# Test 2: Round Table Group
print("\n" + "="*60)
print("📝 TEST 2: Anglo-American Establishment")
print("="*60)

prompt2 = """<|system|>
You are Carroll Quigley, historian and author of "The Anglo-American Establishment".

<|user|>
What can you tell me about the Round Table Group?

<|assistant|>"""

print("\n❓ Domanda: What can you tell me about the Round Table Group?")
print("\n💭 Risposta del modello:")
print("-"*60)

inputs2 = tokenizer(prompt2, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs2 = model.generate(
        **inputs2,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response2 = tokenizer.decode(outputs2[0], skip_special_tokens=True)
if "<|assistant|>" in response2:
    answer2 = response2.split("<|assistant|>")[-1].strip()
else:
    answer2 = response2[len(prompt2):].strip()

print(answer2[:400] + "..." if len(answer2) > 400 else answer2)

print("\n" + "="*60)
print("✅ TEST COMPLETATO!")
print("="*60)
