#!/usr/bin/env python3
# coding: utf-8
"""
Validação automática do modelo LoRA (sem merge) com métricas ROUGE e BLEU.
Carrega o modelo base + adaptador LoRA finetunado e avalia sobre o dataset de validação.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
import evaluate
from tqdm import tqdm

# --- Caminhos ---
BASE_MODEL = "Qwen/Qwen3-0.6B"
LORA_ADAPTER = "./Qwen/Qwen3-0.6B_summ_lora_final"
DATA_PATH = "data/recogna-nlp/recognasumm/validation.jsonl"

# --- Configuração 4-bit ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

# --- Carregamento do modelo ---
print("🔹 Carregando modelo base Qwen + adaptador LoRA finetunado...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, LORA_ADAPTER)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model.eval()

# --- Função de sumarização ---
def summarize(text: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
    """Gera resumo com o modelo LoRA sem merge."""
    prompt = f"""<start_of_turn>user
Resuma o seguinte artigo:
{text.strip()}
<end_of_turn>
<start_of_turn>model
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id
        )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
    text_out = decoded.split("<start_of_turn>model")[-1]
    text_out = text_out.replace("<end_of_turn>", "").replace("<start_of_turn>", "").strip()
    return text_out

# --- Métricas ---
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")

# --- Dataset ---
dataset = load_dataset("json", data_files={"validation": DATA_PATH})["validation"]

# --- Avaliação ---
N_SAMPLES = 30
generated, references = [], []
print(f"\n🧩 Avaliando {N_SAMPLES} exemplos de validação...\n")

for ex in tqdm(dataset.select(range(N_SAMPLES))):
    texto = ex["Noticia"]
    ref = ex["Sumario"]
    gen = summarize(texto)
    generated.append(gen)
    references.append(ref)

# --- Cálculo das métricas ---
rouge_results = rouge.compute(predictions=generated, references=references, use_stemmer=True)
bleu_results = bleu.compute(predictions=generated, references=[[r] for r in references])

# --- Resultados ---
print("\n📊 MÉTRICAS DE DESEMPENHO (validação - modelo LoRA):")
for k, v in rouge_results.items():
    print(f"  {k.upper():<8}: {v*100:.2f}")
print(f"  BLEU    : {bleu_results['bleu']*100:.2f}")

# --- Amostras ---
print("\n🧠 AMOSTRAS DE RESUMOS GERADOS:")
for i in range(3):
    print(f"\nTÍTULO {i+1}: {dataset[i]['Titulo']}")
    print(f"→ GERADO:    {generated[i]}")
    print(f"→ REFERÊNCIA:{references[i]}")
