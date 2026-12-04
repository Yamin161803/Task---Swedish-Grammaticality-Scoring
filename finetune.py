# finetune.py (sketch)
import os
os.environ["USE_HUB_KERNELS"] = "NO"  # Hub kernels crash on Microsoft Store Python; must be set before importing transformers
import json, numpy as np, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed)
from scipy.stats import spearmanr

MODEL = "AI-Sweden-Models/ModernBERT-large"
set_seed(0)

# DaLAJ-GED training split only (score 0 = incorrect, 1 = correct); 5% is held out for validation
dalaj = [json.loads(l) for l in open("data/dalaj-ged-train.jsonl", encoding="utf-8")]
FRACTION = 1 / 6  # use a random sixth of DaLAJ to keep training time down
ds = Dataset.from_list([{"text": r["sentence"], "label": float(r["score"])} for r in dalaj])
ds = ds.shuffle(seed=0).select(range(int(len(ds) * FRACTION)))
ds = ds.train_test_split(test_size=0.05, seed=0)
print(f"{len(ds['train'])} DaLAJ examples for training, {len(ds['test'])} for validation")

tok = AutoTokenizer.from_pretrained(MODEL)
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1)  # num_labels=1 → MSE regression

def metrics(p):
    return {"spearman": spearmanr(p.predictions.squeeze(), p.label_ids).correlation}

args = TrainingArguments("ft-out", 
                        learning_rate=2e-5, 
                        num_train_epochs=1,             # ~5.6k examples: one pass is ~350 steps
                        per_device_train_batch_size=16,
                        warmup_steps=0.1,
                        weight_decay=0.01,
                        bf16=torch.cuda.is_available(),
                        eval_strategy="steps",
                        eval_steps=100,                 # check validation Spearman regularly during the epoch
                        logging_steps=10,               # frequent progress lines
                        optim="adafactor",              # almost no optimizer state: AdamW's 3.2 GB does not fit a 6 GB GPU
                        gradient_checkpointing=True,    # recompute activations instead of storing them, to save memory
                        disable_tqdm=True,
                        save_strategy="no",             # no 4.5 GB checkpoints; only ft-model is saved at the end
                        load_best_model_at_end=False,
    )

Trainer(model=model, 
        args=args, 
        train_dataset=ds["train"], 
        eval_dataset=ds["test"],
        processing_class=tok, 
        compute_metrics=metrics
        ).train()

model.save_pretrained("ft-model"); tok.save_pretrained("ft-model")