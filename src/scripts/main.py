#!/usr/bin/env python3
# coding: utf-8
"""
Script de fine-tuning QLoRA + LoRA para Gemma-270M (adaptado para hardware limitado).
Modificações principais:
 - detecção dinâmica de bf16/float16
 - BitsAndBytesConfig com 4-bit (nf4)
 - prepare_model_for_kbit_training antes do get_peft_model
 - gradient_checkpointing, use_cache=False
 - offload_folder / device_map="auto"
 - LoRA com r reduzido por padrão
 - tratamento de OOM com limpeza de cache e debug
 - DataCollator for causal LM (padding dinâmico)
"""

import os
import gc
import sys
import traceback
import torch
import numpy as np

# Config CUDA / ambiente (ajuste conforme necessário)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# Se quiser que a GPU seja selecionada, mantenha; se quiser todas, comente.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import evaluate

# ---------------------------
# --- CONFIGURAÇÕES GLOBAIS ---
# ---------------------------
DATASET_PATH = "/home/wytcor/PROJECTs/portuguese-summarization/data/recogna-nlp/recognasumm"
# Confirme o caminho para o Gemma local
MODEL_NAME = "data/llm-models/google/gemma-3-270m-it"
MAX_SEQ_LENGTH = 512  # Sugestão: reduzir para 384/256 se VRAM for muito limitada

# ---------------------------
# --- UTILITÁRIOS / DTYPE ---
# ---------------------------
def get_compute_dtype():
    """Detecta se bf16 é suportado; caso contrário retorna float16."""
    if torch.cuda.is_available():
        try:
            # is_bf16_supported funciona em versões recentes do torch/cuda
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float16

def print_memory_status():
    try:
        if torch.cuda.is_available():
            print(torch.cuda.memory_summary())
        else:
            print("CUDA não disponível")
    except Exception as e:
        print("Erro ao obter memory_summary:", e)

# ---------------------------
# --- 1. CARREGAMENTO DATASET ---
# ---------------------------
def load_dataset_local(folder_path: str):
    """Carrega dataset local no formato jsonl (train/validation/test)."""
    print(f"Carregando datasets locais de: {folder_path}")
    try:
        data_files = {
            "train": os.path.join(folder_path, "train.jsonl"),
            "validation": os.path.join(folder_path, "validation.jsonl"),
            "test": os.path.join(folder_path, "test.jsonl")
        }
        raw_datasets = load_dataset("json", data_files=data_files)
        return raw_datasets["train"], raw_datasets["validation"], raw_datasets["test"]
    except Exception as e:
        raise ValueError(f"Erro ao carregar o dataset local: {e}")

# ---------------------------
# --- 2. PREPROCESSAMENTO ---
# ---------------------------
def preprocess_dataset(dataset, tokenizer):
    """
    Formata os pares (Noticia, Sumario) no template do Gemma e tokeniza.
    Mantém padding dinâmico (DataCollator trata o padding).
    """
    def format_for_instruction_tuning(examples):
        template = (
            "<start_of_turn>user\n"
            "Resuma o seguinte artigo: {text}\n"
            "<end_of_turn>\n<start_of_turn>model\n"
            "{summary}<end_of_turn>"
        )

        # ATENÇÃO: nomes das colunas devem corresponder ao seu jsonl
        texts = examples["Noticia"]
        summaries = examples["Sumario"]
        full_prompt = [
            template.format(text=t, summary=s) for t, s in zip(texts, summaries)
        ]

        tokenized = tokenizer(
            full_prompt,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,  # Deixe o DataCollator cuidar do padding
        )
        # Para causal LM, labels = input_ids (o DataCollatorForLanguageModeling irá gerar labels adequados)
        return tokenized

    # Remover colunas antigas (opcional) e aplicar map
    return dataset.map(format_for_instruction_tuning, batched=True, remove_columns=list(dataset.features))

# ---------------------------
# --- 3. CARREGAMENTO DO MODELO QLoRA ---
# ---------------------------
def load_llm_model(llm_model_name: str):
    """Carrega o modelo com quantização 4-bit e aplica preparação para k-bit training + LoRA."""
    compute_dtype = get_compute_dtype()
    print("Compute dtype detectado:", compute_dtype)

    # Para compatibilidade, definimos bnb compute dtype como float16 na maioria dos casos.
    bnb_compute_dtype = torch.float16

    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=bnb_compute_dtype,
    )

    print(f"\nCarregando tokenizer do {llm_model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"\nCarregando modelo {llm_model_name} (4-bit)... Isso pode demorar")
    # device_map="auto" e offload_folder ajudam quando VRAM é limitada
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        quantization_config=nf4_config,
        device_map="auto",
        offload_folder="offload",
        torch_dtype=compute_dtype,
        trust_remote_code=True  # permitir carregar código customizado do checkpoint
    )


    # Preparar o modelo para k-bit training (muito importante antes do PEFT LoRA)
    model = prepare_model_for_kbit_training(model)

    # Economia de memória e estabilidade de treino
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # Config LoRA com r reduzido (menor footprint). Ajuste r/alpha conforme seu hardware.
    peft_config = LoraConfig(
        r=8,  # menor que 16 para reduzir footprint
        lora_alpha=16,
        target_modules=["q_proj", "o_proj", "v_proj", "k_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)

    print("\nParâmetros treináveis (LoRA):")
    model.print_trainable_parameters()

    return model, tokenizer

# ---------------------------
# --- 4. TREINAMENTO E MÉTRICAS ---
# ---------------------------
def trainning_llm_model(model, tokenizer, tokenized_train_ds, tokenized_eval_ds):
    """Configura e executa o Treinamento usando o Hugging Face Trainer."""
    print("\nIniciando Treinamento QLoRA...")

    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        # labels podem ser -100 para tokens que não devem ser considerados
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        return {k: round(v * 100, 4) for k, v in result.items()}

    # Ajuste de argumentos de treino para hardware limitado
    training_args = TrainingArguments(
        output_dir=f"./{os.path.basename(MODEL_NAME)}_summ_lora_results",
        num_train_epochs=3,
        per_device_train_batch_size=1,      # manter 1 para VRAM pequena
        gradient_accumulation_steps=16,     # aumenta para simular batch maior sem usar memória
        learning_rate=2e-4,
        logging_steps=25,
        evaluation_strategy="steps",
        eval_steps=200,   # avaliar menos frequentemente para reduzir overhead
        save_strategy="steps",
        save_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=(get_compute_dtype()==torch.float16),
        bf16=(get_compute_dtype()==torch.bfloat16),
        report_to="none",
        push_to_hub=False,
        optim="paged_adamw_32bit"  # útil quando offloading; se não disponível, use "adamw_torch"
    )

    # DataCollator para causal LM com padding dinâmico
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_ds,
        eval_dataset=tokenized_eval_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    try:
        trainer.train()
    except Exception as e:
        # Tratamento específico para OOM e diagnóstico
        print("\n--- ERRO DURANTE O TREINO ---")
        traceback.print_exc()
        if "out of memory" in str(e).lower() or isinstance(e, RuntimeError):
            print("Detectado possível OOM. Limpando caches e coletando garbage...")
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()
            print_memory_status()
        raise

    # Salvar adaptadores LoRA e tokenizer (evitar salvar modelo inteiro se quiser reduzir espaço)
    # O método save_pretrained em modelos PEFT salva os pesos LoRA
    save_dir = "./gemma_270m_summ_lora_final"
    print(f"Salvando adaptadores e tokenizer em: {save_dir}")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    print("\nTreinamento concluído. O adaptador LoRA foi salvo em:", save_dir)

# ---------------------------
# --- 5. EXECUÇÃO PRINCIPAL ---
# ---------------------------
if __name__ == "__main__":
    try:
        train_ds, eval_ds, test_ds = load_dataset_local(DATASET_PATH)

        # Redução do dataset para prototipagem rápida (ajuste conforme necessidade)
        TRAIN_FRACTION = 0.0125
        train_size = max(1, int(len(train_ds) * TRAIN_FRACTION))
        eval_size = max(1, int(len(eval_ds) * TRAIN_FRACTION))

        train_ds = train_ds.select(range(train_size))
        eval_ds = eval_ds.select(range(eval_size))

        print(f"Datasets reduzidos: Treino={len(train_ds)}, Validação={len(eval_ds)}")

        llm_model, llm_tokenizer = load_llm_model(MODEL_NAME)

        print("\nIniciando pré-processamento (tokenização para Gemma)...")
        tokenized_train_ds = preprocess_dataset(train_ds, llm_tokenizer)
        tokenized_eval_ds = preprocess_dataset(eval_ds, llm_tokenizer)
        print("Pré-processamento concluído.")

        # Execução do treino
        trainning_llm_model(llm_model, llm_tokenizer, tokenized_train_ds, tokenized_eval_ds)

    except Exception as e:
        print(f"\n--- ERRO CRÍTICO ---")
        traceback.print_exc()
        print(f"Ocorreu um erro: {e}")
        print("Sugestões rápidas:")
        print("- Verifique se sua GPU suporta bf16. Caso negativo, o script tentará usar float16.")
        print("- Diminua MAX_SEQ_LENGTH (e.g., 256) e aumente gradient_accumulation_steps.")
        print("- Aumente offload_folder / use device_map='auto' se houver muita memória requerida.")
        sys.exit(1)
