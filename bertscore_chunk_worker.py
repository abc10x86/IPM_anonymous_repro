#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplcache"))

from bert_score import BERTScorer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", type=Path, required=True)
    ap.add_argument("--output-csv", type=Path, required=True)
    ap.add_argument("--model-type", type=str, default="distilroberta-base")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--progress-step", type=int, default=1024)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--rescale-with-baseline", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    preds = []
    golds = []
    with args.input_csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            preds.append(row["pred"])
            golds.append(row["gold"])

    scorer = BERTScorer(
        model_type=args.model_type,
        lang="en",
        device=args.device,
        rescale_with_baseline=args.rescale_with_baseline,
    )

    scores = []
    total = len(preds)
    step = max(args.progress_step, args.batch_size)
    for start in range(0, total, step):
        batch_preds = preds[start : start + step]
        batch_golds = golds[start : start + step]
        _, _, f1 = scorer.score(
            batch_preds,
            batch_golds,
            batch_size=args.batch_size,
            verbose=False,
        )
        scores.extend(float(x) for x in f1)
        print(f"    worker progress: {min(start + step, total)}/{total}", flush=True)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pred", "gold", "bertscore_f1"])
        for pred, gold, score in zip(preds, golds, scores):
            writer.writerow([pred, gold, f"{float(score):.10f}"])


if __name__ == "__main__":
    main()
