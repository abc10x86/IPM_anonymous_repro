#!/usr/bin/env python3
"""
Build cell-level analysis tables from per-question model result CSVs.

Default behavior targets the current paper setup:
  - input root: Result per pattern PRIMARY_VALIDATED_BERTSET
  - labels: primary verdicts from the set-aware validator

Output: one row per
  (model, prompt, family, direction, predicate, sup, card_class, pr_quartile)
with grouped counts and accuracy.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation_label_utils import classify_outcomes as classify_outcomes_with_mode


_WS = re.compile(r"\s+")
CARD_ORDER = ["single", "few", "many"]
PR_ORDER = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_ORDER = ["SOs", "SsO"]


def detect_direction_from_folder(folder_name: str) -> str:
    fn = folder_name.lower()
    if fn.endswith("_sos"):
        return "SOs"
    if fn.endswith("_sso"):
        return "SsO"
    if "sos" in fn:
        return "SOs"
    if "sso" in fn:
        return "SsO"
    return "UNK"


def pattern_family_from_folder(folder_name: str) -> str:
    m = re.match(r"(.+?)_(SOs|SsO)$", folder_name, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return re.sub(r"_(SOs|SsO)$", "", folder_name, flags=re.IGNORECASE)


def looks_like_model_results(df: pd.DataFrame) -> bool:
    if "model_answer" not in df.columns:
        return False
    verdict_cols = [c for c in df.columns if c.startswith("verdict_")]
    if not verdict_cols:
        return False
    needed = {
        "predicate",
        "sup",
        "card_class",
        "pr_quartile",
        "model_name",
        "prompt_mode",
        "question",
    }
    return len(needed.intersection(df.columns)) >= 6


def load_all_results(root_dir: Path) -> pd.DataFrame:
    if not root_dir.exists():
        raise FileNotFoundError(f"root dir not found: {root_dir}")

    frames = []
    folders = [p for p in root_dir.iterdir() if p.is_dir()]
    if not folders:
        raise RuntimeError(f"No subfolders found in {root_dir}")

    for folder in sorted(folders):
        direction = detect_direction_from_folder(folder.name)
        family = pattern_family_from_folder(folder.name)

        for csv_path in sorted(folder.glob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            if not looks_like_model_results(df):
                continue

            df = df.copy()
            df["direction"] = direction
            df["pattern_family"] = family
            df["source_file"] = csv_path.name

            for col in [
                "pattern_id",
                "predicate",
                "sup",
                "card_class",
                "pr_quartile",
                "model_family",
                "model_size",
                "model_name",
                "prompt_mode",
                "question",
                "verdict_primary",
            ]:
                if col not in df.columns:
                    df[col] = np.nan

            df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
            frames.append(df)

    if not frames:
        raise RuntimeError(f"No model-result CSVs found under {root_dir}")

    return pd.concat(frames, ignore_index=True)


def build_cells(raw: pd.DataFrame, label_mode: str = "primary", exclude_unsure: bool = False) -> pd.DataFrame:
    df = raw.dropna(
        subset=[
            "predicate",
            "sup",
            "card_class",
            "pr_quartile",
            "model_name",
            "prompt_mode",
            "direction",
            "pattern_family",
        ]
    ).copy()

    df = classify_outcomes_with_mode(df, label_mode=label_mode)

    if exclude_unsure:
        df = df[df["is_unsure"] == 0].copy()

    group_cols = [
        "model_name",
        "model_family",
        "model_size",
        "prompt_mode",
        "pattern_family",
        "direction",
        "pattern_id",
        "predicate",
        "sup",
        "card_class",
        "pr_quartile",
    ]

    cells = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n=("question", "size"),
            c=("is_correct", "sum"),
            n_unsure=("is_unsure", "sum"),
            n_hallucination=("is_hallucination", "sum"),
            acc=("is_correct", "mean"),
        )
        .reset_index()
    )

    cells["accuracy_pct"] = 100.0 * cells["acc"]
    cells["log10_sup"] = np.log10(cells["sup"].astype(float))

    cells["cluster_id"] = (
        cells["pattern_family"].astype(str)
        + "::"
        + cells["predicate"].astype(str)
        + "::"
        + cells["direction"].astype(str)
    )

    cells["card_class"] = pd.Categorical(cells["card_class"], categories=CARD_ORDER, ordered=True)
    cells["pr_quartile"] = pd.Categorical(cells["pr_quartile"], categories=PR_ORDER, ordered=True)
    cells["direction"] = pd.Categorical(cells["direction"], categories=DIRECTION_ORDER, ordered=True)

    cells = cells.replace([np.inf, -np.inf], np.nan).dropna(subset=["log10_sup", "accuracy_pct", "n", "c"])
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description="Build analysis cells.csv from model outputs")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET",
        help="Folder containing pattern-direction subfolders with model result CSVs",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "analysis_out_decomposition_primary" / "cells.csv",
        help="Output cells.csv path",
    )
    parser.add_argument(
        "--label-mode",
        choices=["legacy", "primary"],
        default="primary",
        help="Outcome labeling rule to use when building grouped cells.",
    )
    parser.add_argument(
        "--exclude-unsure",
        action="store_true",
        help="Exclude rows where output is unsure",
    )
    args = parser.parse_args()

    raw = load_all_results(args.root_dir)
    cells = build_cells(raw, label_mode=args.label_mode, exclude_unsure=args.exclude_unsure)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out_csv, index=False)

    print(f"Loaded rows: {len(raw):,}")
    print(f"Cells rows: {len(cells):,}")
    print(f"Questions total (sum n): {int(cells['n'].sum()):,}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
