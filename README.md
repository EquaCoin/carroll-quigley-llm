# Quigley Training - Carroll Quigley AI

Sistema di training LoRA + RAG per addestrare un modello LLM a rispondere come **Carroll Quigley**.

## ⚠️ Note Legali Importanti

Questo progetto include tool e codice per lavorare con opere protette da copyright. 
**I file PDF dei libri NON sono inclusi nella repository** - devono essere ottenuti legalmente dall'utente.

Il progetto è fornito per scopi educativi e di ricerca. L'uso dei contenuti dei libri rientra nel fair use quando:
- Utilizzato per analisi accademica
- Non redistribuito commercialmente
- Con attribuzione all'autore originale

## 📋 Architettura

- 🎯 **LoRA Fine-tuning**: Addestramento su contenuti dei libri di Quigley
- 📚 **RAG**: Indice vettoriale FAISS con citazioni precise
- 🤖 **Modelli supportati**: Mistral, Qwen, Phi, e altri via Ollama

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/tuouser/quigley-training.git
cd quigley-training

# Setup ambiente
chmod +x setup.sh
./setup.sh
source venv/bin/activate

# Scarica legalmente i libri di Quigley e mettili in documents/
# Poi prepara il dataset:
python3 scripts/prepare_quigley_dataset.py

# Training (opzionale, richiede GPU)
python3 scripts/train_quigley_lora.py --model Qwen/Qwen2.5-7B-Instruct

# Chat con RAG
python3 quigley_rag_chat.py
```

## 📁 Struttura

```
quigley-training/
├── documents/          # Libri PDF (da ottenere legalmente)
├── scripts/            # Script di training e preparazione
├── models/             # Modelli generati (esclusi da git)
├── data/               # Dataset generati
├── rag_db/             # Indice vettoriale FAISS
└── README.md
```

## 📚 Opere Supportate

- "Tragedy and Hope" (1966)
- "The Evolution of Civilizations" (1961/1979)
- "The Anglo-American Establishment" (1981)
- "Weapons Systems and Political Stability" (1983)

## 🤝 Contributing

Pull request benvenute! Per modifiche importanti, apri prima una issue.

## 📄 License

MIT License - vedi LICENSE
