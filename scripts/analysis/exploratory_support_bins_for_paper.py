"""
Support-frequency exploratory analysis for paper reporting.

Input:
  - analysis_out_decomposition/cells.csv

Outputs (default: analysis_out_exploratory):
  - table_sup_bin_edges_global.csv
  - table_sup_accuracy_by_quartile_card_bin.csv
  - table_sup_low_high_contrast_by_quartile_card.csv
  - table_sup_accuracy_by_card_bin.csv
  - paper_table_sup_low_high_contrast.tex
  - paper_table_sup_bin_edges.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CARD_ORDER = ["single", "few", "many"]
Q_ORDER = ["Q1", "Q2", "Q3", "Q4"]
BIN_ORDER = ["S1(low)", "S2", "S3", "S4(high)"]
PROMPT_ORDER = ["few", "zero"]


def weighted_accuracy(g: pd.DataFrame) -> float:
    w = g["n"].astype(float)
    if w.sum() <= 0:
        return np.nan
    return float(100.0 * np.average(g["acc"].astype(float), weights=w))


def build_support_bins(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    q25 = float(df["sup"].quantile(0.25))
    q50 = float(df["sup"].quantile(0.50))
    q75 = float(df["sup"].quantile(0.75))

    # Global fixed bins on raw support frequency (sup), shared across all groups.
    # Closed-right intervals to include exact quantile boundary values in lower bins.
    edges = [-np.inf, q25, q50, q75, np.inf]
    labels = BIN_ORDER
    out = df.copy()
    out["sup_bin"] = pd.cut(out["sup"], bins=edges, labels=labels, include_lowest=True, right=True)
    return out, {"q25": q25, "q50": q50, "q75": q75}


def write_edges_table(edges: dict[str, float], out_csv: Path, out_tex: Path) -> None:
    q25, q50, q75 = edges["q25"], edges["q50"], edges["q75"]
    rows = [
        {"sup_bin": "S1(low)", "definition": f"sup <= {q25:.0f}"},
        {"sup_bin": "S2", "definition": f"{q25:.0f} < sup <= {q50:.0f}"},
        {"sup_bin": "S3", "definition": f"{q50:.0f} < sup <= {q75:.0f}"},
        {"sup_bin": "S4(high)", "definition": f"sup > {q75:.0f}"},
    ]
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption{Global support-frequency bins used in the exploratory analysis.}\\label{tab:sup-bin-edges}\n"
        "\\begin{tabular}{ll}\n"
        "\\toprule\n"
        "Bin & Definition \\\\\n"
        "\\midrule\n"
        f"S1(low) & $sup \\le {q25:.0f}$ \\\\\n"
        f"S2 & ${q25:.0f} < sup \\le {q50:.0f}$ \\\\\n"
        f"S3 & ${q50:.0f} < sup \\le {q75:.0f}$ \\\\\n"
        f"S4(high) & $sup > {q75:.0f}$ \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    out_tex.write_text(tex)


def aggregate_tables(df: pd.DataFrame, out_dir: Path) -> None:
    # Full bin table by quartile x cardinality
    full_rows = []
    for (q, card, b), g in df.groupby(["pr_quartile", "card_class", "sup_bin"], dropna=False):
        if pd.isna(b):
            continue
        full_rows.append(
            {
                "pr_quartile": q,
                "card_class": card,
                "sup_bin": str(b),
                "n_cells": int(len(g)),
                "n_questions": int(g["n"].sum()),
                "accuracy_pct": weighted_accuracy(g),
                "sup_min": float(g["sup"].min()),
                "sup_max": float(g["sup"].max()),
            }
        )
    full = pd.DataFrame(full_rows)
    full["pr_quartile"] = pd.Categorical(full["pr_quartile"], categories=Q_ORDER, ordered=True)
    full["card_class"] = pd.Categorical(full["card_class"], categories=CARD_ORDER, ordered=True)
    full["sup_bin"] = pd.Categorical(full["sup_bin"], categories=BIN_ORDER, ordered=True)
    full = full.sort_values(["pr_quartile", "card_class", "sup_bin"]).reset_index(drop=True)
    full.to_csv(out_dir / "table_sup_accuracy_by_quartile_card_bin.csv", index=False)

    # Overall by card x bin
    cb_rows = []
    for (card, b), g in df.groupby(["card_class", "sup_bin"], dropna=False):
        if pd.isna(b):
            continue
        cb_rows.append(
            {
                "card_class": card,
                "sup_bin": str(b),
                "n_questions": int(g["n"].sum()),
                "accuracy_pct": weighted_accuracy(g),
                "sup_min": float(g["sup"].min()),
                "sup_max": float(g["sup"].max()),
            }
        )
    cb = pd.DataFrame(cb_rows)
    cb["card_class"] = pd.Categorical(cb["card_class"], categories=CARD_ORDER, ordered=True)
    cb["sup_bin"] = pd.Categorical(cb["sup_bin"], categories=BIN_ORDER, ordered=True)
    cb = cb.sort_values(["card_class", "sup_bin"]).reset_index(drop=True)
    cb.to_csv(out_dir / "table_sup_accuracy_by_card_bin.csv", index=False)

    # Low-high contrast (S4 - S1) by quartile x cardinality
    contrast_rows = []
    for q in Q_ORDER:
        for card in CARD_ORDER:
            sub = full[(full["pr_quartile"] == q) & (full["card_class"] == card)]
            s1 = sub[sub["sup_bin"] == "S1(low)"]
            s4 = sub[sub["sup_bin"] == "S4(high)"]
            s1r = s1.iloc[0] if not s1.empty else None
            s4r = s4.iloc[0] if not s4.empty else None
            contrast_rows.append(
                {
                    "pr_quartile": q,
                    "card_class": card,
                    "n_questions_low": (int(s1r["n_questions"]) if s1r is not None else np.nan),
                    "acc_low_pct": (float(s1r["accuracy_pct"]) if s1r is not None else np.nan),
                    "low_sup_range": (
                        f"{int(s1r['sup_min'])}-{int(s1r['sup_max'])}" if s1r is not None else np.nan
                    ),
                    "n_questions_high": (int(s4r["n_questions"]) if s4r is not None else np.nan),
                    "acc_high_pct": (float(s4r["accuracy_pct"]) if s4r is not None else np.nan),
                    "high_sup_range": (
                        f"{int(s4r['sup_min'])}-{int(s4r['sup_max'])}" if s4r is not None else np.nan
                    ),
                    "delta_high_minus_low_pp": (
                        float(s4r["accuracy_pct"] - s1r["accuracy_pct"])
                        if (s1r is not None and s4r is not None)
                        else np.nan
                    ),
                    "note": (
                        ""
                        if (s1r is not None and s4r is not None)
                        else ("missing S1 in this subgroup" if s1r is None else "missing S4 in this subgroup")
                    ),
                }
            )

    contrast = pd.DataFrame(contrast_rows)
    contrast["pr_quartile"] = pd.Categorical(contrast["pr_quartile"], categories=Q_ORDER, ordered=True)
    contrast["card_class"] = pd.Categorical(contrast["card_class"], categories=CARD_ORDER, ordered=True)
    contrast = contrast.sort_values(["pr_quartile", "card_class"]).reset_index(drop=True)
    contrast.to_csv(out_dir / "table_sup_low_high_contrast_by_quartile_card.csv", index=False)

    # LaTeX compact contrast table
    t = contrast.copy()
    for c in ["acc_low_pct", "acc_high_pct", "delta_high_minus_low_pp"]:
        t[c] = t[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Low-vs-high support contrast by prominence quartile and cardinality class (global support bins).}",
        "\\label{tab:sup-low-high-contrast}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Quartile & Card. & $n_{low}$ & Acc$_{low}$\\% & $n_{high}$ & Acc$_{high}$\\% & $\\Delta$(high-low) pp \\\\",
        "\\midrule",
    ]
    for _, r in t.iterrows():
        tex_lines.append(
            f"{r['pr_quartile']} & {r['card_class']} & "
            f"{'' if pd.isna(r['n_questions_low']) else int(r['n_questions_low'])} & "
            f"{r['acc_low_pct']} & "
            f"{'' if pd.isna(r['n_questions_high']) else int(r['n_questions_high'])} & "
            f"{r['acc_high_pct']} & "
            f"{r['delta_high_minus_low_pp']} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "paper_table_sup_low_high_contrast.tex").write_text("\n".join(tex_lines))

    # Prompt-specific full table by prompt x quartile x cardinality x bin
    pfull_rows = []
    for (pm, q, card, b), g in df.groupby(["prompt_mode", "pr_quartile", "card_class", "sup_bin"], dropna=False):
        if pd.isna(b):
            continue
        pfull_rows.append(
            {
                "prompt_mode": pm,
                "pr_quartile": q,
                "card_class": card,
                "sup_bin": str(b),
                "n_cells": int(len(g)),
                "n_questions": int(g["n"].sum()),
                "accuracy_pct": weighted_accuracy(g),
                "sup_min": float(g["sup"].min()),
                "sup_max": float(g["sup"].max()),
            }
        )
    pfull = pd.DataFrame(pfull_rows)
    pfull["prompt_mode"] = pd.Categorical(pfull["prompt_mode"], categories=PROMPT_ORDER, ordered=True)
    pfull["pr_quartile"] = pd.Categorical(pfull["pr_quartile"], categories=Q_ORDER, ordered=True)
    pfull["card_class"] = pd.Categorical(pfull["card_class"], categories=CARD_ORDER, ordered=True)
    pfull["sup_bin"] = pd.Categorical(pfull["sup_bin"], categories=BIN_ORDER, ordered=True)
    pfull = pfull.sort_values(["prompt_mode", "pr_quartile", "card_class", "sup_bin"]).reset_index(drop=True)
    pfull.to_csv(out_dir / "table_sup_accuracy_by_prompt_quartile_card_bin.csv", index=False)

    # Prompt-specific low-high contrast (S4 - S1)
    pcontrast_rows = []
    for pm in PROMPT_ORDER:
        for q in Q_ORDER:
            for card in CARD_ORDER:
                sub = pfull[(pfull["prompt_mode"] == pm) & (pfull["pr_quartile"] == q) & (pfull["card_class"] == card)]
                s1 = sub[sub["sup_bin"] == "S1(low)"]
                s4 = sub[sub["sup_bin"] == "S4(high)"]
                s1r = s1.iloc[0] if not s1.empty else None
                s4r = s4.iloc[0] if not s4.empty else None
                pcontrast_rows.append(
                    {
                        "prompt_mode": pm,
                        "pr_quartile": q,
                        "card_class": card,
                        "n_questions_low": (int(s1r["n_questions"]) if s1r is not None else np.nan),
                        "acc_low_pct": (float(s1r["accuracy_pct"]) if s1r is not None else np.nan),
                        "low_sup_range": (
                            f"{int(s1r['sup_min'])}-{int(s1r['sup_max'])}" if s1r is not None else np.nan
                        ),
                        "n_questions_high": (int(s4r["n_questions"]) if s4r is not None else np.nan),
                        "acc_high_pct": (float(s4r["accuracy_pct"]) if s4r is not None else np.nan),
                        "high_sup_range": (
                            f"{int(s4r['sup_min'])}-{int(s4r['sup_max'])}" if s4r is not None else np.nan
                        ),
                        "delta_high_minus_low_pp": (
                            float(s4r["accuracy_pct"] - s1r["accuracy_pct"])
                            if (s1r is not None and s4r is not None)
                            else np.nan
                        ),
                        "note": (
                            ""
                            if (s1r is not None and s4r is not None)
                            else ("missing S1 in this subgroup" if s1r is None else "missing S4 in this subgroup")
                        ),
                    }
                )

    pcontrast = pd.DataFrame(pcontrast_rows)
    pcontrast["prompt_mode"] = pd.Categorical(pcontrast["prompt_mode"], categories=PROMPT_ORDER, ordered=True)
    pcontrast["pr_quartile"] = pd.Categorical(pcontrast["pr_quartile"], categories=Q_ORDER, ordered=True)
    pcontrast["card_class"] = pd.Categorical(pcontrast["card_class"], categories=CARD_ORDER, ordered=True)
    pcontrast = pcontrast.sort_values(["prompt_mode", "pr_quartile", "card_class"]).reset_index(drop=True)
    pcontrast.to_csv(out_dir / "table_sup_low_high_contrast_by_prompt_quartile_card.csv", index=False)

    # LaTeX prompt-specific contrast table
    pt = pcontrast.copy()
    for c in ["acc_low_pct", "acc_high_pct", "delta_high_minus_low_pp"]:
        pt[c] = pt[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    ptex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Low-vs-high support contrast by prompt mode, prominence quartile, and cardinality class (global support bins).}",
        "\\label{tab:sup-low-high-contrast-by-prompt}",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "Prompt & Quartile & Card. & $n_{low}$ & Acc$_{low}$\\% & $n_{high}$ & Acc$_{high}$\\% & $\\Delta$(high-low) pp \\\\",
        "\\midrule",
    ]
    for _, r in pt.iterrows():
        ptex_lines.append(
            f"{r['prompt_mode']} & {r['pr_quartile']} & {r['card_class']} & "
            f"{'' if pd.isna(r['n_questions_low']) else int(r['n_questions_low'])} & "
            f"{r['acc_low_pct']} & "
            f"{'' if pd.isna(r['n_questions_high']) else int(r['n_questions_high'])} & "
            f"{r['acc_high_pct']} & "
            f"{r['delta_high_minus_low_pp']} \\\\"
        )
    ptex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "paper_table_sup_low_high_contrast_by_prompt.tex").write_text("\n".join(ptex_lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Support-bin exploratory analysis for paper.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_exploratory",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.cells_csv)
    need = ["sup", "n", "acc", "pr_quartile", "card_class"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in {args.cells_csv}: {miss}")
    df = df.dropna(subset=need).copy()
    df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df = df.dropna(subset=["sup", "n", "acc"])
    df = df[(df["sup"] > 0) & (df["n"] > 0)]

    binned, edges = build_support_bins(df)
    write_edges_table(
        edges,
        out_csv=args.out_dir / "table_sup_bin_edges_global.csv",
        out_tex=args.out_dir / "paper_table_sup_bin_edges.tex",
    )
    aggregate_tables(binned, args.out_dir)

    print(f"[ok] support-bin analysis written to {args.out_dir}")
    print(f"[ok] q25={edges['q25']:.0f}, q50={edges['q50']:.0f}, q75={edges['q75']:.0f}")


if __name__ == "__main__":
    main()
