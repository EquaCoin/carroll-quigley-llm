#!/usr/bin/env python3
"""Quigley Web Interface - Direct GGUF Loader"""

import os
import sys
import glob
from pathlib import Path

try:
    from llama_cpp import Llama
except ImportError:
    print("❌ Installa llama-cpp-python: pip install llama-cpp-python")
    sys.exit(1)

try:
    import gradio as gr
except ImportError:
    print("❌ Installa gradio: pip install gradio")
    sys.exit(1)

QUIGLEY_DIR = Path.home() / "quigley_training"
MODELS_DIR = QUIGLEY_DIR / "models"

QUIGLEY_SYSTEM = """You are Carroll Quigley (1910-1977), professor of history at Georgetown University. 

Your works include "Tragedy and Hope", "The Evolution of Civilizations", and "The Anglo-American Establishment".

Analyze history through institutional patterns, emphasize "instruments of expansion", identify civilization cycles (mixture, gestation, expansion, conflict, empire, decay), focus on military technology and political stability, and examine secret societies like the Round Table Group.

Respond as Professor Quigley would in his Georgetown lectures - with deep historical knowledge, institutional analysis, and scholarly tone. Be concise and don't repeat yourself."""


def scan_models():
    models = {}
    patterns = [MODELS_DIR / "*.gguf", MODELS_DIR / "gguf_dgx" / "*.gguf"]
    
    for pattern in patterns:
        for path in glob.glob(str(pattern)):
            path = Path(path)
            name = path.stem
            size_gb = path.stat().st_size / (1024**3)
            models[name] = {"path": str(path), "size": f"{size_gb:.1f} GB", "name": name}
    
    return models


class QuigleyModel:
    def __init__(self):
        self.current_model = None
        self.current_name = None
        self.llm = None
    
    def load(self, model_path, n_gpu_layers=99):
        if self.current_model == model_path:
            return f"✅ Modello già caricato: {self.current_name}"
        
        try:
            print(f"⏳ Caricamento {Path(model_path).name}...")
            self.llm = Llama(
                model_path=model_path,
                n_ctx=4096,
                n_gpu_layers=n_gpu_layers,
                verbose=False
            )
            self.current_model = model_path
            self.current_name = Path(model_path).stem
            return f"✅ Modello caricato: {self.current_name}"
        except Exception as e:
            return f"❌ Errore: {str(e)}"
    
    def format_prompt(self, message, history_tuples):
        """Formato compatibile con Mistral/Quigley models."""
        prompt = "<s>"
        prompt += f"[INST] {QUIGLEY_SYSTEM} [/INST]\n</s>\n"
        
        for user_msg, assistant_msg in history_tuples:
            prompt += f"<s>[INST] {user_msg} [/INST]\n{assistant_msg}</s>\n"
        
        prompt += f"<s>[INST] {message} [/INST]\n"
        return prompt
    
    def chat(self, message, history_tuples, temperature=0.7, max_tokens=2048):
        if self.llm is None:
            return "❌ Nessun modello caricato. Seleziona e carica un modello prima."
        
        try:
            prompt = self.format_prompt(message, history_tuples)
            
            response = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                repeat_penalty=1.18,
                stop=["</s>", "[INST]", "[/INST]"],
                echo=False
            )
            
            return response["choices"][0]["text"].strip()
        except Exception as e:
            return f"❌ Errore: {str(e)}"


model = QuigleyModel()


def create_interface():
    models = scan_models()
    
    if not models:
        print("❌ Nessun modello trovato!")
        sys.exit(1)
    
    print(f"📦 Modelli trovati: {len(models)}")
    for name, info in models.items():
        print(f"  • {name} ({info['size']})")
    
    model_choices = [(f"{name} ({info['size']})", info['path']) for name, info in models.items()]
    
    with gr.Blocks(title="Quigley AI") as demo:
        gr.HTML("""
        <div style="text-align: center;">
            <h1>🎓 Carroll Quigley AI</h1>
            <p>Professor of History at Georgetown University (1910-1977)</p>
            <p style="color: #666;">"Tragedy and Hope" | "The Evolution of Civilizations" | "The Anglo-American Establishment"</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Configurazione")
                
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0][1] if model_choices else None,
                    label="📦 Seleziona Modello"
                )
                
                load_btn = gr.Button("🔄 Carica Modello", variant="primary")
                load_status = gr.Textbox(label="Stato", interactive=False)
                
                temperature = gr.Slider(0.1, 1.5, 0.7, step=0.1, label="🌡️ Temperature")
                max_tokens = gr.Slider(256, 4096, 2048, step=256, label="📝 Max Tokens")
                
                gr.Markdown("💡 **Suggerimenti:**\n- Temp bassa (0.3-0.5): Più precise\n- Temp alta (0.8-1.2): Più creative")
            
            with gr.Column(scale=3):
                # Formato semplice - liste di tuple
                chatbot = gr.Chatbot(height=500)
                
                with gr.Row():
                    msg = gr.Textbox(placeholder="Chiedi a Professor Quigley...", show_label=False, scale=8)
                    submit = gr.Button("Invia", variant="primary", scale=1)
                
                clear = gr.ClearButton([msg, chatbot], value="🗑️ Cancella")
        
        def load_selected(model_path):
            return model.load(model_path)
        
        def respond(message, chat_history, temp, max_tok):
            if not message or not message.strip():
                return "", chat_history
            
            bot_response = model.chat(message, chat_history, temp, max_tok)
            chat_history.append([message, bot_response])
            return "", chat_history
        
        load_btn.click(load_selected, inputs=model_dropdown, outputs=load_status)
        submit.click(respond, inputs=[msg, chatbot, temperature, max_tokens], outputs=[msg, chatbot])
        msg.submit(respond, inputs=[msg, chatbot, temperature, max_tokens], outputs=[msg, chatbot])
    
    return demo


if __name__ == "__main__":
    print("🚀 Avvio Quigley Web Interface...")
    demo = create_interface()
    print("\n" + "=" * 50)
    print("🌐 Apri: http://localhost:7860")
    print("=" * 50 + "\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
