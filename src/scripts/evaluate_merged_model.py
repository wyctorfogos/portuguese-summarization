#!/usr/bin/env python3
# coding: utf-8
"""
Avaliador automático de desempenho de modelo de sumarização.
Mede métricas ROUGE (1, 2, L) e BLEU entre resumos gerados e esperados.
Compatível com modelos instruídos no formato Gemma/Qwen (<start_of_turn>user ...).
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import evaluate
import numpy as np
from tqdm import tqdm

# --- Caminhos ---
MODEL_PATH = "./Qwen3-0.6B_summ_lora_final"
DATA_PATH = "data/recogna-nlp/recognasumm/validation.jsonl"  # ajuste conforme seu dataset

# --- Carrega modelo ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
)
model.eval()

# --- Função de sumarização ---
def summarize(text: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
    """Gera resumo com o modelo finetunado."""
    prompt = f"""<start_of_turn>user
Resuma o seguinte texto:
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

# --- Carrega dataset ---
dataset = load_dataset("json", data_files={"validation": DATA_PATH})["validation"]

# --- Avaliação em lote ---
generated_summaries = []
reference_summaries = []

N_SAMPLES = 30  # número de exemplos de validação (ajuste conforme necessidade)
for ex in tqdm(dataset.select(range(N_SAMPLES))):
    texto = ex["Noticia"]
    ref = ex["Sumario"]
    gen = summarize(texto)
    generated_summaries.append(gen)
    reference_summaries.append(ref)

# --- Calcula métricas ---
rouge_results = rouge.compute(predictions=generated_summaries, references=reference_summaries, use_stemmer=True)
bleu_results = bleu.compute(predictions=generated_summaries, references=[[r] for r in reference_summaries])

# --- Resultados ---
print("\n📊 MÉTRICAS DE DESEMPENHO (validação):")
for k, v in rouge_results.items():
    print(f"  {k.upper():<8}: {v*100:.2f}")

print(f"  BLEU    : {bleu_results['bleu']*100:.2f}")

# --- Amostra qualitativa ---
print("\n🧩 AMOSTRAS DE RESUMOS GERADOS:")
for i in range(3):
    print(f"\nTEXTO {i+1}: {dataset[i]['Titulo']}")
    print(f"→ GERADO:    {generated_summaries[i]}")
    print(f"→ REFERÊNCIA:{reference_summaries[i]}")
