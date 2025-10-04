#!/usr/bin/env python3
# coding: utf-8
"""
Treinamento QLoRA + LoRA (Qwen2.5-1.5B-Instruct)
Otimizado para GPUs com 12GB VRAM.
Adições:
 - Logging detalhado (loss, tempo, métricas)
 - Salvamento incremental de checkpoints
 - Limpeza de cache entre epochs
 - Exportação de métricas para CSV
 - Uso de apply_chat_template (nativo Qwen)
 - Máscara de prompt (-100)
"""

import os, gc, sys, time, traceback
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from dataclasses import dataclass
from typing import Dict, List, Optional
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import evaluate

# ---------------------------
# CONFIGURAÇÕES
# ---------------------------
DATASET_PATH = "./data/recogna-nlp/recognasumm"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # pode trocar por "Qwen/Qwen3-0.6B"
MAX_SEQ_LENGTH = 512
LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)

# CUDA
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ---------------------------
# UTILITÁRIOS
# ---------------------------
def get_compute_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def clean_memory():
    gc.collect()
    torch.cuda.empty_cache()

# ---------------------------
# DATASET
# ---------------------------
def load_dataset_local(path):
    data_files = {
        "train": os.path.join(path, "train.jsonl"),
        "validation": os.path.join(path, "validation.jsonl"),
    }
    raw = load_dataset("json", data_files=data_files)
    return raw["train"], raw["validation"]

def preprocess_dataset(dataset, tokenizer):
    """
    Usa o template nativo do Qwen e cria labels com -100 no prompt.
    """
    tokenizer.padding_side = "right"

    def build_batch(examples):
        input_ids_list, attn_list, labels_list = [], [], []

        for text, summary in zip(examples["Noticia"], examples["Sumario"]):
            chat = [
                {"role": "user", "content": f"Resuma o seguinte artigo:\n{text.strip()}"},
                {"role": "assistant", "content": summary.strip()},
            ]

            prompt_ids = tokenizer.apply_chat_template(
                chat[:-1],
                tokenize=True,
                add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(chat, tokenize=True)

            input_ids = full_ids
            attn_mask = [1] * len(input_ids)
            labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]

            if len(input_ids) > MAX_SEQ_LENGTH:
                input_ids = input_ids[:MAX_SEQ_LENGTH]
                attn_mask = attn_mask[:MAX_SEQ_LENGTH]
                labels = labels[:MAX_SEQ_LENGTH]

            input_ids_list.append(input_ids)
            attn_list.append(attn_mask)
            labels_list.append(labels)

        return {
            "input_ids": input_ids_list,
            "attention_mask": attn_list,
            "labels": labels_list
        }

    return dataset.map(build_batch, batched=True, remove_columns=list(dataset.features))

# ---------------------------
# COLLATORS
# ---------------------------
@dataclass
class SimpleCausalCollator:
    tokenizer: any
    pad_to_multiple_of: Optional[int] = 8

    def __call__(self, features: List[Dict]):
        batch = {}
        for key in ["input_ids", "attention_mask", "labels"]:
            tensors = [torch.tensor(f[key], dtype=torch.long) for f in features]
            padded = torch.nn.utils.rnn.pad_sequence(
                tensors,
                batch_first=True,
                padding_value=(self.tokenizer.pad_token_id if key != "labels" else -100),
            )
            if self.pad_to_multiple_of:
                pad_len = (-padded.shape[1]) % self.pad_to_multiple_of
                if pad_len:
                    pad_val = self.tokenizer.pad_token_id if key != "labels" else -100
                    extra = torch.full((padded.shape[0], pad_len), pad_val, dtype=torch.long)
                    padded = torch.cat([padded, extra], dim=1)
            batch[key] = padded
        return batch

# ---------------------------
# MODELO
# ---------------------------
def load_llm_model(model_name):
    dtype = get_compute_dtype()
    print("🧠 Compute dtype:", dtype)

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"\n🔹 Carregando modelo {model_name} em 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_cfg,
        device_map="auto",
        offload_folder="offload",
        torch_dtype=dtype,
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.1,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj"
        ],
        bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    return model, tokenizer

# ---------------------------
# TRAINER CUSTOM
# ---------------------------
class LoggingTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_path = os.path.join(LOG_DIR, f"training_metrics_{int(time.time())}.csv")
        self.log_data = []

    def log(self, logs):
        super().log(logs)
        logs["step"] = self.state.global_step
        logs["epoch"] = self.state.epoch
        self.log_data.append(logs)
        pd.DataFrame(self.log_data).to_csv(self.log_path, index=False)

    def training_step(self, model, inputs, num_items_in_batch=None):
        clean_memory()
        return super().training_step(model, inputs, num_items_in_batch)

# ---------------------------
# TREINAMENTO
# ---------------------------
def train_model(model, tokenizer, train_ds, val_ds):
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        res = rouge.compute(predictions=preds, references=labels)
        return {k: round(v * 100, 4) for k, v in res.items()}

    args = TrainingArguments(
        output_dir=f"./{os.path.basename(MODEL_NAME)}_summ_lora_results",
        num_train_epochs=5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=(get_compute_dtype()==torch.float16),
        bf16=(get_compute_dtype()==torch.bfloat16),
        report_to="none",
        push_to_hub=False,
        optim="paged_adamw_32bit",
    )

    collator = SimpleCausalCollator(tokenizer=tokenizer)
    trainer = LoggingTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print("\n🚀 Iniciando treino...\n")
    trainer.train()
    print("\n✅ Treino finalizado!")

    save_dir = f"./{os.path.basename(MODEL_NAME)}_summ_lora_final"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"💾 Modelo salvo em: {save_dir}")

# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    try:
        train_ds, val_ds = load_dataset_local(DATASET_PATH)
        TRAIN_FRAC = 0.0125
        train_ds = train_ds.select(range(max(1, int(len(train_ds) * TRAIN_FRAC))))
        val_ds = val_ds.select(range(max(1, int(len(val_ds) * TRAIN_FRAC))))

        print(f"📊 Dataset reduzido: Treino={len(train_ds)} | Validação={len(val_ds)}")

        model, tokenizer = load_llm_model(MODEL_NAME)
        print("\n🔄 Tokenizando datasets...")
        train_tok = preprocess_dataset(train_ds, tokenizer)
        val_tok = preprocess_dataset(val_ds, tokenizer)

        train_model(model, tokenizer, train_tok, val_tok)

    except Exception as e:
        print("\n--- ERRO CRÍTICO ---")
        traceback.print_exc()
        print(f"Ocorreu um erro: {e}")
        sys.exit(1)
