from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "models/quigley_mistral_merged"
output_path = "models/historian-quigley-v2.gguf"

print("Caricamento modello...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

print(f"Modello caricato: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parametri")
print("Nota: Per GGUF usa llama.cpp convert_hf_to_gguf.py")
print("o carica direttamente in Ollama dal formato HF")
