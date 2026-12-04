import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix,
                             precision_recall_curve, mean_absolute_error, mean_squared_error)
from scipy.stats import spearmanr, pearsonr, kendalltau

parser = argparse.ArgumentParser(description="Run a submission's predict.py on the test set, time it and score it.")
parser.add_argument("--repo", default=".", help="folder containing the submission's predict.py")
parser.add_argument("--input", default="data/test.jsonl")
parser.add_argument("--labels", default="data/test_labels.jsonl")
parser.add_argument("--output", default="scores.jsonl")
parser.add_argument("--threshold", type=float, default=0.5, help="score at or above which a text counts as 'good'")
parser.add_argument("--gold-threshold", type=float, default=0.5, help="gold score above which a text counts as 'good'")
args = parser.parse_args()
inp, out = Path(args.input).resolve(), Path(args.output).resolve()

start = time.perf_counter()
subprocess.run([sys.executable, "predict.py", "--input", str(inp), "--output", str(out)], cwd=args.repo, check=True)
elapsed = time.perf_counter() - start  # the whole run, including model loading

labels = {r["id"]: r for r in map(json.loads, open(args.labels, encoding="utf-8"))}
scores = {r["id"]: r["score"] for r in map(json.loads, open(out, encoding="utf-8"))}
assert scores.keys() == labels.keys(), "predict.py must write exactly one score per input id"
assert all(0 <= s <= 1 for s in scores.values()), "every score must be between 0 and 1"

ids = sorted(labels)
pred = np.array([scores[i] for i in ids])
gold_score = np.array([labels[i]["score"] for i in ids])
gold_good = gold_score > args.gold_threshold  # gold class derived from the gold score, not the 'label' field

# Ranking metrics: no threshold needed
spearman = spearmanr(gold_score, pred).correlation
kendall = kendalltau(gold_score, pred).correlation
pearson = pearsonr(gold_score, pred)[0]
auc = roc_auc_score(gold_good, pred)
pr_auc = average_precision_score(gold_good, pred)  # 'good' is the positive class

# Classification metrics at the chosen threshold
hard = pred >= args.threshold
tn, fp, fn, tp = confusion_matrix(gold_good, hard, labels=[False, True]).ravel()

# Threshold that maximises F1 on this test set: optimistic, report only for reference
prec, rec, thr = precision_recall_curve(gold_good, pred)
f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
best = int(np.argmax(f1s))

print(f"\n{len(ids)} test examples ({gold_good.sum()} good, {(~gold_good).sum()} bad), "
      "timing covers the whole predict.py run including model loading\n")

print("| Spearman | ROC-AUC | Time (s) | Samples/min |")
print("|---|---|---|---|")
print(f"| {spearman:.3f} | {auc:.3f} | {elapsed:.1f} | {len(ids) / elapsed * 60:.0f} |")

print("\nRanking and regression (against the gold score)\n")
print("| Kendall tau | Pearson | PR-AUC (good) | MAE | RMSE |")
print("|---|---|---|---|---|")
print(f"| {kendall:.3f} | {pearson:.3f} | {pr_auc:.3f} | {mean_absolute_error(gold_score, pred):.3f} "
      f"| {np.sqrt(mean_squared_error(gold_score, pred)):.3f} |")

print(f"\nClassification at threshold {args.threshold} (score >= threshold means 'good')\n")
print("| Accuracy | Balanced acc. | Precision | Recall | F1 (good) | F1 (bad) | Macro F1 | MCC |")
print("|---|---|---|---|---|---|---|---|")
print(f"| {accuracy_score(gold_good, hard):.3f} | {balanced_accuracy_score(gold_good, hard):.3f} "
      f"| {precision_score(gold_good, hard, zero_division=0):.3f} | {recall_score(gold_good, hard, zero_division=0):.3f} "
      f"| {f1_score(gold_good, hard, zero_division=0):.3f} | {f1_score(~gold_good, ~hard, zero_division=0):.3f} "
      f"| {f1_score(gold_good, hard, average='macro', zero_division=0):.3f} | {matthews_corrcoef(gold_good, hard):.3f} |")
print(f"\nConfusion matrix: TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"Best F1 (good) on this test set: {f1s[best]:.3f} at threshold {thr[best]:.3f} "
      "(tuned on the test set, so optimistic: for reference only)")
