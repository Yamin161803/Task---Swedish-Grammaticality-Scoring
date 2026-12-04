import os
os.environ["USE_HUB_KERNELS"] = "NO"  # Hub kernels crash on Microsoft Store Python; must be set before importing transformers
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

MODEL = "AI-Sweden-Models/ModernBERT-large"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    return tok, model


@torch.no_grad()
def embed(texts, tok, model, batch_size=16):
    collate = lambda b: tok(b, padding=True, truncation=True, max_length=128, return_tensors="pt")
    out = []
    loader = DataLoader(texts, batch_size=batch_size, collate_fn=collate)
    for enc in tqdm(loader, desc="Embedding", unit="batch"):
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())  # mean over real tokens only
    return torch.cat(out).numpy()


@torch.no_grad()
def score_finetuned(texts, model_dir, batch_size=32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    collate = lambda b: tok(b, padding=True, truncation=True, max_length=128, return_tensors="pt")
    out = []
    for enc in tqdm(DataLoader(texts, batch_size=batch_size, collate_fn=collate), desc="Scoring", unit="batch"):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):  # same precision as training
            logits = model(**enc.to(device)).logits
        out.append(logits.float().squeeze(-1).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score Swedish texts for grammatical correctness (0 = poor, 1 = good).")
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default="ft-model", help="fine-tuned model folder saved by finetune.py")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    scores = np.clip(score_finetuned([r["text"] for r in rows], args.model), 0, 1)  # regression head can overshoot

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")
