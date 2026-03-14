#!/usr/bin/env python3
"""
Post-hoc robustness check for the paper's primary validation rule.

This script does not rerun any LLM inference. It loads the stored per-row
evaluation CSVs, reconstructs the current paper label:

    correct := verdict_bert_cosine == correct OR verdict_rouge_l == correct
    unsure  := model_answer == 'unsure' OR any verdict == 'unsure'
    hallucination := otherwise

It then computes true BERTScore F1 on a stratified held-out sample and
compares an alternative rule:

    correct_alt := BERTScore_F1 >= tau OR verdict_rouge_l == correct

The purpose is diagnostic: quantify agreement and check whether the main
prompt/cardinality/direction trends are materially unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from bert_score import BERTScorer
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
ROOT_DEFAULT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
OUT_DEFAULT = REPO_ROOT / "outputs" / "analysis_out_bertscore_robustness"


def lower(x: object) -> str:
    return str(x or "").strip().lower()


def current_labels(row: dict) -> tuple[str, bool]:
    ans = lower(row.get("model_answer", ""))
    v_bert = lower(row.get("verdict_bert_cosine", ""))
    v_rouge = lower(row.get("verdict_rouge_l", ""))
    v_exact = lower(row.get("verdict_exact_match", ""))

    is_unsure = ans == "unsure" or v_bert == "unsure" or v_rouge == "unsure" or v_exact == "unsure"
    if is_unsure:
        return "unsure", True
    is_correct = (v_bert == "correct") or (v_rouge == "correct")
    return ("correct" if is_correct else "hallucination"), False


def iter_rows(root: Path):
    for csv_path in sorted(root.rglob("*.csv")):
        try:
            with open(csv_path, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                needed = {"answer", "model_answer", "verdict_rouge_l", "verdict_bert_cosine"}
                if not needed.issubset(reader.fieldnames or []):
                    continue
                for row in reader:
                    row["_source_file"] = str(csv_path.name)
                    yield row
        except Exception:
            continue


def build_sample(rows, per_stratum: int, seed: int, balance_by_current_label: bool):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    total_rows = 0
    total_non_unsure = 0

    for row in rows:
        total_rows += 1
        label, is_unsure = current_labels(row)
        if is_unsure:
            continue
        total_non_unsure += 1
        prompt = lower(row.get("prompt_mode", ""))
        card = lower(row.get("card_class", ""))
        direction = str(row.get("question", "") or "")
        # Prefer explicit direction if present; otherwise recover from source path.
        if "SOs" in str(row.get("_source_file", "")):
            direction = "SOs"
        elif "SsO" in str(row.get("_source_file", "")):
            direction = "SsO"
        else:
            direction = lower(row.get("direction", ""))
        if balance_by_current_label:
            key = (prompt, card, direction, label)
        else:
            key = (prompt, card, direction)
        buckets[key].append({
            "prompt_mode": prompt,
            "card_class": card,
            "direction": direction,
            "answer": str(row.get("answer", "") or ""),
            "model_answer": str(row.get("model_answer", "") or ""),
            "verdict_rouge_l": lower(row.get("verdict_rouge_l", "")),
            "current_label": label,
        })

    sampled = []
    stratum_sizes = {}
    for key, bucket in sorted(buckets.items()):
        stratum_sizes["|".join(key)] = len(bucket)
        if len(bucket) <= per_stratum:
            sampled.extend(bucket)
        else:
            sampled.extend(rng.sample(bucket, per_stratum))

    return sampled, total_rows, total_non_unsure, stratum_sizes


def accuracy_by(df: pd.DataFrame, group_cols: list[str], label_col: str) -> pd.DataFrame:
    grp = (
        df.groupby(group_cols, dropna=False)[label_col]
        .apply(lambda s: (s == "correct").mean() * 100.0)
        .reset_index(name="accuracy_pct")
    )
    return grp


def compute_bertscore_f1(df: pd.DataFrame, args: argparse.Namespace) -> list[float]:
    scorer = BERTScorer(
        model_type=args.model_type,
        lang="en",
        device=args.device,
        rescale_with_baseline=args.rescale_with_baseline,
    )
    scores: list[float] = []
    n = len(df)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch = df.iloc[start:end]
        _, _, f1 = scorer.score(
            batch["model_answer"].tolist(),
            batch["answer"].tolist(),
            batch_size=args.batch_size,
            verbose=False,
        )
        scores.extend(float(x) for x in f1)
        print(f"Scored {end}/{n} rows")
    return scores


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sampled, total_rows, total_non_unsure, stratum_sizes = build_sample(
        iter_rows(args.root_dir),
        per_stratum=args.per_stratum,
        seed=args.seed,
        balance_by_current_label=args.balance_by_current_label,
    )
    if not sampled:
        raise RuntimeError("No eligible non-unsure rows found.")

    df = pd.DataFrame(sampled)

    # Compute true BERTScore F1 on the held-out sample.
    df["bertscore_f1"] = compute_bertscore_f1(df, args)
    df["alt_label"] = [
        "correct" if (f1 >= args.threshold or rouge == "correct") else "hallucination"
        for f1, rouge in zip(df["bertscore_f1"], df["verdict_rouge_l"])
    ]

    agreement = (df["current_label"] == df["alt_label"]).mean() * 100.0
    counts = Counter(
        (
            ("current_correct" if c == "correct" else "current_halluc"),
            ("alt_correct" if a == "correct" else "alt_halluc"),
        )
        for c, a in zip(df["current_label"], df["alt_label"])
    )

    # Group-level trend comparison.
    by_prompt_card_dir_current = accuracy_by(df, ["prompt_mode", "card_class", "direction"], "current_label")
    by_prompt_card_dir_alt = accuracy_by(df, ["prompt_mode", "card_class", "direction"], "alt_label")
    merged = by_prompt_card_dir_current.merge(
        by_prompt_card_dir_alt,
        on=["prompt_mode", "card_class", "direction"],
        suffixes=("_current", "_alt"),
    )
    merged["delta_pp"] = merged["accuracy_pct_alt"] - merged["accuracy_pct_current"]

    by_prompt_card_current = accuracy_by(df, ["prompt_mode", "card_class"], "current_label")
    by_prompt_card_alt = accuracy_by(df, ["prompt_mode", "card_class"], "alt_label")
    merged_pc = by_prompt_card_current.merge(
        by_prompt_card_alt,
        on=["prompt_mode", "card_class"],
        suffixes=("_current", "_alt"),
    )
    merged_pc["delta_pp"] = merged_pc["accuracy_pct_alt"] - merged_pc["accuracy_pct_current"]

    df.to_csv(args.output_dir / "bertscore_sample_rows.csv", index=False)
    merged.to_csv(args.output_dir / "bertscore_by_prompt_card_direction.csv", index=False)
    merged_pc.to_csv(args.output_dir / "bertscore_by_prompt_cardinality.csv", index=False)
    with open(args.output_dir / "sample_stratum_sizes.json", "w", encoding="utf-8") as fh:
        json.dump(stratum_sizes, fh, indent=2, sort_keys=True)

    summary = {
        "root_dir": str(args.root_dir),
        "sample_size": int(len(df)),
        "population_rows_total": int(total_rows),
        "population_rows_non_unsure": int(total_non_unsure),
        "per_stratum_cap": int(args.per_stratum),
        "seed": int(args.seed),
        "model_type": args.model_type,
        "threshold": float(args.threshold),
        "balance_by_current_label": bool(args.balance_by_current_label),
        "agreement_pct": round(float(agreement), 4),
        "confusion_counts": {f"{k[0]}__{k[1]}": int(v) for k, v in sorted(counts.items())},
        "max_abs_delta_prompt_card_dir_pp": round(float(merged["delta_pp"].abs().max()), 4),
        "max_abs_delta_prompt_card_pp": round(float(merged_pc["delta_pp"].abs().max()), 4),
    }
    with open(args.output_dir / "bertscore_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))
    print("\nPrompt x cardinality deltas (pp):")
    print(merged_pc.to_string(index=False))
    print("\nPrompt x cardinality x direction deltas (pp):")
    print(merged.to_string(index=False))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-dir", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--per-stratum", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--model-type", type=str, default="distilroberta-base")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--rescale-with-baseline", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--balance-by-current-label", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())
