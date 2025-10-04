#!/usr/bin/env python3
# coding: utf-8
"""
Script para fundir (merge) o modelo LoRA finetunado com o modelo base.
Resultado: um modelo completo e independente, que pode ser carregado
diretamente via AutoModelForCausalLM.from_pretrained().
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- Caminhos ---
BASE_MODEL = "Qwen/Qwen3-0.6B"                    # modelo base
LORA_ADAPTER = "./Qwen/Qwen3-0.6B_summ_lora_final" # modelo LoRA finetunado
MERGED_OUTPUT = "./Qwen/Qwen3-0.6B_summ_merged"    # onde salvar o modelo final

print("🚀 Iniciando merge do modelo LoRA com o modelo base...\n")

# --- Configuração para carregar em 4-bit (opcional; ajusta para seu hardware) ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

# --- 1. Carregar modelo base ---
print("🔹 Carregando modelo base...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    trust_remote_code=True,
)

# --- 2. Carregar adaptadores LoRA ---
print("🔹 Carregando adaptadores LoRA finetunados...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER)

# --- 3. Mesclar e descarregar LoRA ---
print("🔹 Fundindo pesos LoRA com o modelo base...")
merged_model = model.merge_and_unload()

# --- 4. Salvar modelo completo ---
print("💾 Salvando modelo final em:", MERGED_OUTPUT)
merged_model.save_pretrained(MERGED_OUTPUT)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(MERGED_OUTPUT)

print("\n✅ Merge concluído com sucesso!")
print(f"Modelo final salvo em: {MERGED_OUTPUT}")
print("Agora você pode carregá-lo diretamente com AutoModelForCausalLM.")
