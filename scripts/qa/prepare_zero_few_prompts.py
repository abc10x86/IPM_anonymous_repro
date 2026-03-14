#!/usr/bin/env python3
"""
Create zero-shot and predicate-aligned few-shot prompts from QA CSV.

Few-shot prompt format uses 2 in-context examples from the same predicate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ZERO_INSTR = "Answer with only the entity name(s), comma-separated when multiple."
FEW_INSTR = (
    "Answer with only the entity name(s), comma-separated when multiple. "
    "Follow the examples and do not add explanations."
)


def build_prompts(df: pd.DataFrame) -> pd.DataFrame:
    needed = {"predicate", "question", "answer"}
    missing = needed.difference(df.columns)
    if missing:
        raise ValueError(f"QA CSV missing required columns: {sorted(missing)}")

    work = df.copy().reset_index(drop=True)

    # Deterministic pools per predicate
    pools = {}
    for pred, g in work.groupby("predicate", sort=True):
        pool = g[["question", "answer"]].drop_duplicates().sort_values("question").reset_index(drop=True)
        pools[pred] = pool

    zero_prompts = []
    few_prompts = []

    for _, row in work.iterrows():
        pred = row["predicate"]
        q = str(row["question"])

        pool = pools[pred]
        ex = pool[pool["question"] != q].head(2)
        if len(ex) < 2:
            ex = pool.head(2)

        zero = f"{ZERO_INSTR}\n\nQuestion: {q}\nAnswer:"

        ex_lines = []
        for i in range(len(ex)):
            ex_q = str(ex.iloc[i]["question"])
            ex_a = str(ex.iloc[i]["answer"])
            ex_lines.append(f"Example {i+1}\nQ: {ex_q}\nA: {ex_a}")
        block = "\n\n".join(ex_lines)
        few = f"{FEW_INSTR}\n\n{block}\n\nQuestion: {q}\nAnswer:"

        zero_prompts.append(zero)
        few_prompts.append(few)

    work["prompt_zero"] = zero_prompts
    work["prompt_few"] = few_prompts
    return work


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare zero/few-shot prompts from QA CSV")
    ap.add_argument("--qa-csv", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.qa_csv)
    out = build_prompts(df)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(f"Input rows: {len(df):,}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
