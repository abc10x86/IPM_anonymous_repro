"""
Exploratory outcomes table for the beginning of Results.

Builds a QA-level descriptive table by:
  model_name x prompt_mode x pr_quartile x card_class

Metrics:
  - accuracy_pct
  - unsure_pct
  - hallucination_pct
  - n_questions

Default input is the relabeled 12-folder result tree used by the paper analyses.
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


ROOT_DEFAULT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
OUT_DEFAULT = REPO_ROOT / "outputs" / "analysis_out_exploratory"

PR_ORDER = ["Q1", "Q2", "Q3", "Q4"]
CARD_ORDER = ["single", "few", "many"]
PROMPT_ORDER = ["few", "zero"]
SIZE_ORDER = ["small", "medium", "large"]


def _lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _looks_like_model_results(df: pd.DataFrame) -> bool:
    if "model_answer" not in df.columns:
        return False
    if not any(c.startswith("verdict_") for c in df.columns):
        return False
    needed = {"model_name", "model_size", "prompt_mode", "pr_quartile", "card_class", "question"}
    return len(needed.intersection(df.columns)) >= 5


def _is_unsure_token(s: pd.Series) -> pd.Series:
    # Accept common forms: "unsure", "_unsure", case-insensitive.
    return _lower(s).str.match(r"^_?unsure$")


def load_all_results(root_dir: Path) -> pd.DataFrame:
    if not root_dir.exists():
        raise FileNotFoundError(f"ROOT_DIR not found: {root_dir}")

    frames: list[pd.DataFrame] = []
    csv_files = sorted(root_dir.rglob("*.csv"))
    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if not _looks_like_model_results(df):
            continue

        needed_cols = [
            "model_name",
            "model_size",
            "prompt_mode",
            "pr_quartile",
            "card_class",
            "question",
            "model_answer",
            "verdict_exact_match",
            "verdict_rouge_l",
            "verdict_bert_cosine",
            "verdict_primary",
        ]
        for c in needed_cols:
            if c not in df.columns:
                df[c] = np.nan
        frames.append(df[needed_cols].copy())

    if not frames:
        raise RuntimeError(f"No model-result CSVs found under {root_dir}")
    return pd.concat(frames, ignore_index=True)


def build_table(raw: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    df = raw.dropna(subset=["model_name", "prompt_mode", "pr_quartile", "card_class"]).copy()
    df = classify_outcomes_with_mode(df, label_mode=label_mode)

    group_cols = ["model_name", "prompt_mode", "pr_quartile", "card_class"]
    out = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_questions=("question", "size"),
            n_correct=("is_correct", "sum"),
            n_unsure=("is_unsure", "sum"),
            n_hallucination=("is_hallucination", "sum"),
        )
        .reset_index()
    )

    out["accuracy_pct"] = 100.0 * out["n_correct"] / out["n_questions"]
    out["unsure_pct"] = 100.0 * out["n_unsure"] / out["n_questions"]
    out["hallucination_pct"] = 100.0 * out["n_hallucination"] / out["n_questions"]
    out["check_sum_pct"] = out["accuracy_pct"] + out["unsure_pct"] + out["hallucination_pct"]

    out["prompt_mode"] = pd.Categorical(out["prompt_mode"], categories=PROMPT_ORDER, ordered=True)
    out["pr_quartile"] = pd.Categorical(out["pr_quartile"], categories=PR_ORDER, ordered=True)
    out["card_class"] = pd.Categorical(out["card_class"], categories=CARD_ORDER, ordered=True)
    out = out.sort_values(["model_name", "prompt_mode", "pr_quartile", "card_class"]).reset_index(drop=True)

    return out


def build_outcomes_table_by_size(raw: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    """
    Aggregated outcomes table by:
      model_size x prompt_mode x pr_quartile x card_class
    Metrics:
      accuracy_pct, unsure_pct, hallucination_pct
    """
    df = raw.dropna(subset=["model_size", "prompt_mode", "pr_quartile", "card_class"]).copy()
    df = classify_outcomes_with_mode(df, label_mode=label_mode)
    df["model_size"] = _lower(df["model_size"])
    df = df[df["model_size"].isin(SIZE_ORDER)].copy()

    out = (
        df.groupby(["model_size", "prompt_mode", "pr_quartile", "card_class"], dropna=False)
        .agg(
            n_questions=("question", "size"),
            n_correct=("is_correct", "sum"),
            n_unsure=("is_unsure", "sum"),
            n_hallucination=("is_hallucination", "sum"),
        )
        .reset_index()
    )
    out["accuracy_pct"] = 100.0 * out["n_correct"] / out["n_questions"]
    out["unsure_pct"] = 100.0 * out["n_unsure"] / out["n_questions"]
    out["hallucination_pct"] = 100.0 * out["n_hallucination"] / out["n_questions"]
    out["check_sum_pct"] = out["accuracy_pct"] + out["unsure_pct"] + out["hallucination_pct"]
    out["model_size"] = pd.Categorical(out["model_size"], categories=SIZE_ORDER, ordered=True)
    out["prompt_mode"] = pd.Categorical(out["prompt_mode"], categories=PROMPT_ORDER, ordered=True)
    out["pr_quartile"] = pd.Categorical(out["pr_quartile"], categories=PR_ORDER, ordered=True)
    out["card_class"] = pd.Categorical(out["card_class"], categories=CARD_ORDER, ordered=True)
    out = out.sort_values(["model_size", "prompt_mode", "pr_quartile", "card_class"]).reset_index(drop=True)
    return out


def write_latex_longtable(df: pd.DataFrame, out_path: Path) -> None:
    view = df.copy()
    for c in ["accuracy_pct", "unsure_pct", "hallucination_pct", "check_sum_pct"]:
        view[c] = view[c].map(lambda x: f"{x:.2f}")

    lines = []
    lines.append("\\begin{longtable}{lllrcccc}")
    lines.append("\\caption{Exploratory outcomes by model, prompt mode, prominence quartile, and cardinality class.}\\\\")
    lines.append("\\label{tab:exploratory-outcomes-full}\\\\")
    lines.append("\\toprule")
    lines.append("Model & Prompt & Quartile & Card. & $n$ & Acc.\\% & Unsure\\% & Halluc.\\% \\\\")
    lines.append("\\midrule")
    lines.append("\\endfirsthead")
    lines.append("\\toprule")
    lines.append("Model & Prompt & Quartile & Card. & $n$ & Acc.\\% & Unsure\\% & Halluc.\\% \\\\")
    lines.append("\\midrule")
    lines.append("\\endhead")
    lines.append("\\midrule")
    lines.append("\\multicolumn{8}{r}{\\emph{Continued on next page}} \\\\")
    lines.append("\\midrule")
    lines.append("\\endfoot")
    lines.append("\\bottomrule")
    lines.append("\\endlastfoot")

    for _, r in view.iterrows():
        model = str(r["model_name"]).replace("_", "\\_")
        prompt = str(r["prompt_mode"])
        q = str(r["pr_quartile"])
        card = str(r["card_class"])
        n = int(r["n_questions"])
        acc = r["accuracy_pct"]
        uns = r["unsure_pct"]
        hal = r["hallucination_pct"]
        lines.append(f"{model} & {prompt} & {q} & {card} & {n} & {acc} & {uns} & {hal} \\\\")

    lines.append("\\end{longtable}")
    out_path.write_text("\n".join(lines) + "\n")


def write_latex_longtable_size_outcomes(df: pd.DataFrame, out_path: Path) -> None:
    view = df.copy()
    for c in ["accuracy_pct", "unsure_pct", "hallucination_pct"]:
        view[c] = view[c].map(lambda x: f"{x:.2f}")

    lines = []
    lines.append("\\begin{longtable}{lllrcccc}")
    lines.append(
        "\\caption{Outcomes aggregated by model size, prompt mode, prominence quartile, and cardinality class.}\\\\"
    )
    lines.append("\\label{tab:exploratory-outcomes-by-size}\\\\")
    lines.append("\\toprule")
    lines.append("Size & Prompt & Quartile & Card. & $n$ & Acc.\\% & Unsure\\% & Halluc.\\% \\\\")
    lines.append("\\midrule")
    lines.append("\\endfirsthead")
    lines.append("\\toprule")
    lines.append("Size & Prompt & Quartile & Card. & $n$ & Acc.\\% & Unsure\\% & Halluc.\\% \\\\")
    lines.append("\\midrule")
    lines.append("\\endhead")
    lines.append("\\midrule")
    lines.append("\\multicolumn{8}{r}{\\emph{Continued on next page}} \\\\")
    lines.append("\\midrule")
    lines.append("\\endfoot")
    lines.append("\\bottomrule")
    lines.append("\\endlastfoot")

    for _, r in view.iterrows():
        size = str(r["model_size"])
        prompt = str(r["prompt_mode"])
        q = str(r["pr_quartile"])
        card = str(r["card_class"])
        n = int(r["n_questions"])
        acc = r["accuracy_pct"]
        uns = r["unsure_pct"]
        hal = r["hallucination_pct"]
        lines.append(f"{size} & {prompt} & {q} & {card} & {n} & {acc} & {uns} & {hal} \\\\")

    lines.append("\\end{longtable}")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build exploratory QA outcomes table.")
    parser.add_argument("--root-dir", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--label-mode", choices=["legacy", "primary"], default="primary")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_results(args.root_dir)
    table = build_table(raw, label_mode=args.label_mode)
    table_by_size = build_outcomes_table_by_size(raw, label_mode=args.label_mode)

    table_csv = out_dir / "table_exploratory_outcomes_model_prompt_quartile_card.csv"
    table_tex = out_dir / "table_exploratory_outcomes_model_prompt_quartile_card.tex"
    summary_csv = out_dir / "table_exploratory_outcomes_summary.csv"
    size_outcomes_csv = out_dir / "table_exploratory_outcomes_modelsize_prompt_quartile_card.csv"
    size_outcomes_tex = out_dir / "table_exploratory_outcomes_modelsize_prompt_quartile_card.tex"
    size_csv = out_dir / "table_exploratory_accuracy_modelsize_prompt_quartile_card.csv"
    size_tex = out_dir / "table_exploratory_accuracy_modelsize_prompt_quartile_card.tex"

    table.to_csv(table_csv, index=False)
    write_latex_longtable(table, table_tex)
    table_by_size.to_csv(size_outcomes_csv, index=False)
    write_latex_longtable_size_outcomes(table_by_size, size_outcomes_tex)

    # Backward-compatible accuracy-only export
    acc_only = table_by_size[["model_size", "prompt_mode", "pr_quartile", "card_class", "n_questions", "n_correct", "accuracy_pct"]]
    acc_only.to_csv(size_csv, index=False)
    write_latex_longtable_size_outcomes(
        table_by_size[["model_size", "prompt_mode", "pr_quartile", "card_class", "n_questions", "accuracy_pct", "unsure_pct", "hallucination_pct"]],
        size_tex,
    )

    # Short summary useful for quick mention in text.
    totals = pd.DataFrame(
        [
            {
                "n_questions_total": int(table["n_questions"].sum()),
                "accuracy_pct_overall": float(
                    100.0 * table["n_correct"].sum() / table["n_questions"].sum()
                ),
                "unsure_pct_overall": float(
                    100.0 * table["n_unsure"].sum() / table["n_questions"].sum()
                ),
                "hallucination_pct_overall": float(
                    100.0 * table["n_hallucination"].sum() / table["n_questions"].sum()
                ),
                "n_rows_model_prompt_quartile_card": int(len(table)),
                "n_models": int(table["model_name"].nunique()),
            }
        ]
    )
    totals.to_csv(summary_csv, index=False)

    print(f"[ok] wrote: {table_csv}")
    print(f"[ok] wrote: {table_tex}")
    print(f"[ok] wrote: {size_outcomes_csv}")
    print(f"[ok] wrote: {size_outcomes_tex}")
    print(f"[ok] wrote: {size_csv}")
    print(f"[ok] wrote: {size_tex}")
    print(f"[ok] wrote: {summary_csv}")


if __name__ == "__main__":
    main()
