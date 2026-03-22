FROM nvcr.io/nvidia/pytorch:26.01-py3-igpu

# 🔧 Variabili d'ambiente per evitare conflitti
# Disabilita apex che causa problemi con transformers recenti
ENV TRANSFORMERS_NO_APEX=1

# Aggiorna pip
RUN pip install --upgrade pip

# Installa PyTorch per CUDA 12.6 (compatibile con GB10 sm_121)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# Installa le librerie necessarie per il training LoRA
# Versioni testate e compatibili
RUN pip install --no-cache-dir \
    transformers>=4.45.0,<5.0.0 \
    peft>=0.12.0 \
    trl>=0.11.0 \
    datasets>=2.20.0 \
    accelerate>=0.34.0 \
    bitsandbytes>=0.43.0 \
    sentencepiece \
    protobuf \
    scipy \
    ninja

# Directory di lavoro
WORKDIR /workspace/quigley

# Default: bash
CMD ["/bin/bash"]
