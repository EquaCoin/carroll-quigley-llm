import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_path = "/workspace/quigley/models/mistral_7b"
lora_path = "/workspace/quigley/models/quigley_lora_v2"
output_path = "/workspace/quigley/models/quigley_mistral_merged"

print("Caricamento Mistral 7B...")
model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

print("Applicazione LoRA Quigley...")
model = PeftModel.from_pretrained(model, lora_path)

print("Merge...")
model = model.merge_and_unload()

print("Salvataggio...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print(f"Modello salvato in: {output_path}")
