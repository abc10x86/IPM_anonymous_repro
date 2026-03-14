#!/usr/bin/env python3
"""
Cross-model consistency analysis.

Goal
----
Check whether different models fail on the same schema patterns.

Main outputs
------------
analysis_out_cross_model_consistency/
  table_schema_unit_accuracy.csv
  table_schema_unit_residual_accuracy.csv
  table_pairwise_spearman_raw.csv
  table_pairwise_spearman_residual.csv
  table_pairwise_overlap_bottomk.csv
  table_pairwise_summary_by_prompt.csv
  table_hard_unit_prevalence_k20.csv
  table_universal_hard_units_k20.csv
  table_model_specific_hard_units_k20.csv
  table_cross_model_overview.csv
  table_glm_controls_coefficients.csv
  paper_table_cross_model_overview.tex
  paper_table_cross_model_universal_hard.tex
  paper_draft_cross_model_consistency_section.tex
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


PROMPT_LEVELS = ["few", "zero"]


def canon_prompt_mode(x: str) -> str:
    s = str(x).strip().lower()
    s = s.replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return str(x).strip().lower()


def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = [
        "model_name",
        "prompt_mode",
        "pattern_family",
        "direction",
        "predicate",
        "sup",
        "card_class",
        "pr_quartile",
        "n",
        "acc",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    out = df.copy()
    out["prompt_mode"] = out["prompt_mode"].map(canon_prompt_mode)
    out["pattern_family"] = out["pattern_family"].astype(str).str.replace("Televisionshow", "TelevisionShow", regex=False)
    out["direction"] = out["direction"].astype(str).str.strip()
    out["predicate"] = out["predicate"].astype(str).str.strip()
    out["model_name"] = out["model_name"].astype(str).str.strip()

    for c in ["sup", "n", "acc"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["sup", "n", "acc", "model_name", "prompt_mode", "pattern_family", "direction", "predicate"])
    out = out[(out["sup"] > 0) & (out["n"] > 0)].copy()

    out["acc_pct"] = 100.0 * out["acc"]
    out["log10_sup"] = np.log10(out["sup"])
    out["schema_unit"] = (
        out["pattern_family"].astype(str)
        + "::"
        + out["direction"].astype(str)
        + "::"
        + out["predicate"].astype(str)
    )
    out["prompt_mode"] = pd.Categorical(out["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    out = out.dropna(subset=["prompt_mode"]).copy()
    return out


def aggregate_schema_unit(df: pd.DataFrame, min_unit_n: int) -> pd.DataFrame:
    work = df.copy()
    work["n_correct_est_row"] = work["n"] * work["acc"]
    agg = (
        work.groupby(
            ["model_name", "prompt_mode", "schema_unit", "pattern_family", "direction", "predicate"],
            observed=True,
            as_index=False,
        )
        .agg(
            n_total=("n", "sum"),
            n_correct_est=("n_correct_est_row", "sum"),
            mean_log10_sup=("log10_sup", "mean"),
        )
    )
    agg["accuracy_pct"] = 100.0 * agg["n_correct_est"] / agg["n_total"]
    agg = agg[agg["n_total"] >= float(min_unit_n)].copy()
    return agg


def fit_controls_and_residualize(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fit_df = df.copy()
    fit = smf.wls(
        "acc_pct ~ log10_sup + C(card_class) + C(pr_quartile) + C(direction) + "
        "C(pattern_family) + C(prompt_mode) + C(model_name)",
        data=fit_df,
        weights=fit_df["n"],
    ).fit()

    fit_df["acc_resid_pct"] = fit_df["acc_pct"] - fit.fittedvalues
    agg = (
        fit_df.groupby(
            ["model_name", "prompt_mode", "schema_unit", "pattern_family", "direction", "predicate"],
            observed=True,
            as_index=False,
        )
        .apply(
            lambda g: pd.Series(
                {
                    "n_total": float(g["n"].sum()),
                    "resid_accuracy_pct": float(np.average(g["acc_resid_pct"], weights=g["n"])),
                    "mean_log10_sup": float(np.average(g["log10_sup"], weights=g["n"])),
                }
            )
        )
        .reset_index(drop=True)
    )

    coef = pd.DataFrame(
        {
            "term": fit.params.index,
            "coef": fit.params.values,
            "se": fit.bse.values,
            "t": fit.tvalues.values,
            "p": fit.pvalues.values,
        }
    )
    return agg, coef


def pairwise_spearman(
    unit_tbl: pd.DataFrame,
    value_col: str,
    min_common_units: int,
) -> pd.DataFrame:
    rows: List[Dict] = []
    for pm in PROMPT_LEVELS:
        sub = unit_tbl[unit_tbl["prompt_mode"] == pm].copy()
        if sub.empty:
            continue
        piv = sub.pivot_table(index="model_name", columns="schema_unit", values=value_col, aggfunc="mean")
        models = sorted(piv.index.tolist())
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                a = piv.loc[models[i]]
                b = piv.loc[models[j]]
                common = a.notna() & b.notna()
                n_common = int(common.sum())
                if n_common < min_common_units:
                    continue
                rho, p = spearmanr(a[common], b[common])
                rows.append(
                    {
                        "prompt_mode": pm,
                        "model_a": models[i],
                        "model_b": models[j],
                        "n_common_units": n_common,
                        "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
                        "p_value": float(p) if pd.notna(p) else np.nan,
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["prompt_mode", "model_a", "model_b"]).reset_index(drop=True)
    return out


def _bottom_k_set(g: pd.DataFrame, frac: float) -> List[str]:
    n_units = int(g["schema_unit"].nunique())
    if n_units <= 0:
        return []
    k = max(1, int(math.ceil(frac * n_units)))
    s = g.sort_values(["accuracy_pct", "schema_unit"], ascending=[True, True]).head(k)
    return s["schema_unit"].tolist()


def pairwise_bottomk_overlap(
    unit_tbl: pd.DataFrame,
    bottom_k_fracs: Iterable[float],
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, float], List[str]]]:
    hard_sets: Dict[Tuple[str, str, float], List[str]] = {}
    for pm in PROMPT_LEVELS:
        for model, g in unit_tbl[unit_tbl["prompt_mode"] == pm].groupby("model_name", observed=True):
            for frac in bottom_k_fracs:
                hard_sets[(pm, str(model), float(frac))] = _bottom_k_set(g, float(frac))

    rows: List[Dict] = []
    for pm in PROMPT_LEVELS:
        model_list = sorted(unit_tbl[unit_tbl["prompt_mode"] == pm]["model_name"].unique().tolist())
        for frac in bottom_k_fracs:
            for i in range(len(model_list)):
                for j in range(i + 1, len(model_list)):
                    a = set(hard_sets.get((pm, model_list[i], float(frac)), []))
                    b = set(hard_sets.get((pm, model_list[j], float(frac)), []))
                    if not a or not b:
                        continue
                    inter = len(a.intersection(b))
                    union = len(a.union(b))
                    rows.append(
                        {
                            "prompt_mode": pm,
                            "bottom_k_frac": float(frac),
                            "model_a": model_list[i],
                            "model_b": model_list[j],
                            "k_a": int(len(a)),
                            "k_b": int(len(b)),
                            "intersection": int(inter),
                            "jaccard": float(inter / union) if union > 0 else np.nan,
                            "overlap_at_k": float(inter / min(len(a), len(b))) if min(len(a), len(b)) > 0 else np.nan,
                        }
                    )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["prompt_mode", "bottom_k_frac", "model_a", "model_b"]).reset_index(drop=True)
    return out, hard_sets


def hard_unit_prevalence(
    unit_tbl: pd.DataFrame,
    hard_sets: Dict[Tuple[str, str, float], List[str]],
    target_frac: float,
    universal_threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: List[Dict] = []
    meta = unit_tbl[["prompt_mode", "schema_unit", "pattern_family", "direction", "predicate", "accuracy_pct"]].copy()
    meta = (
        meta.groupby(["prompt_mode", "schema_unit", "pattern_family", "direction", "predicate"], observed=True, as_index=False)
        .agg(mean_accuracy_pct=("accuracy_pct", "mean"))
    )

    for pm in PROMPT_LEVELS:
        models = sorted(unit_tbl[unit_tbl["prompt_mode"] == pm]["model_name"].unique().tolist())
        n_models = len(models)
        if n_models == 0:
            continue

        unit_to_models: Dict[str, List[str]] = {}
        for m in models:
            hard_units = hard_sets.get((pm, m, float(target_frac)), [])
            for u in hard_units:
                unit_to_models.setdefault(u, []).append(m)

        for u, mlist in unit_to_models.items():
            rows.append(
                {
                    "prompt_mode": pm,
                    "schema_unit": u,
                    "n_models_hard": int(len(mlist)),
                    "n_models_total": int(n_models),
                    "prevalence": float(len(mlist) / n_models),
                    "models_hard": " | ".join(sorted(mlist)),
                }
            )

    prev = pd.DataFrame(rows)
    if prev.empty:
        return prev, prev.copy(), prev.copy()

    prev = prev.merge(meta, on=["prompt_mode", "schema_unit"], how="left")
    prev = prev.sort_values(["prompt_mode", "prevalence", "mean_accuracy_pct"], ascending=[True, False, True]).reset_index(drop=True)

    uni = prev[prev["prevalence"] >= float(universal_threshold)].copy()
    spec = prev[prev["n_models_hard"] == 1].copy()
    return prev, uni, spec


def summarize(
    unit_tbl: pd.DataFrame,
    rho_raw: pd.DataFrame,
    rho_resid: pd.DataFrame,
    overlap: pd.DataFrame,
    universal: pd.DataFrame,
    specific: pd.DataFrame,
    target_frac: float,
) -> pd.DataFrame:
    rows: List[Dict] = []
    for pm in PROMPT_LEVELS:
        sub_units = unit_tbl[unit_tbl["prompt_mode"] == pm]
        sub_raw = rho_raw[rho_raw["prompt_mode"] == pm]
        sub_res = rho_resid[rho_resid["prompt_mode"] == pm]
        sub_ov = overlap[(overlap["prompt_mode"] == pm) & (np.isclose(overlap["bottom_k_frac"], target_frac))]
        sub_uni = universal[universal["prompt_mode"] == pm] if not universal.empty else pd.DataFrame()
        sub_spec = specific[specific["prompt_mode"] == pm] if not specific.empty else pd.DataFrame()

        rows.append(
            {
                "prompt_mode": pm,
                "n_models": int(sub_units["model_name"].nunique()),
                "n_schema_units": int(sub_units["schema_unit"].nunique()),
                "mean_pairwise_spearman_raw": float(sub_raw["spearman_rho"].mean()) if not sub_raw.empty else np.nan,
                "median_pairwise_spearman_raw": float(sub_raw["spearman_rho"].median()) if not sub_raw.empty else np.nan,
                "mean_pairwise_spearman_resid": float(sub_res["spearman_rho"].mean()) if not sub_res.empty else np.nan,
                "median_pairwise_spearman_resid": float(sub_res["spearman_rho"].median()) if not sub_res.empty else np.nan,
                "mean_jaccard_bottomk": float(sub_ov["jaccard"].mean()) if not sub_ov.empty else np.nan,
                "median_jaccard_bottomk": float(sub_ov["jaccard"].median()) if not sub_ov.empty else np.nan,
                "mean_overlap_at_k": float(sub_ov["overlap_at_k"].mean()) if not sub_ov.empty else np.nan,
                "median_overlap_at_k": float(sub_ov["overlap_at_k"].median()) if not sub_ov.empty else np.nan,
                "n_universal_hard_units": int(len(sub_uni)),
                "n_model_specific_hard_units": int(len(sub_spec)),
            }
        )
    return pd.DataFrame(rows)


def to_tex_overview(df: pd.DataFrame, out: Path, k_percent: int) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    d = df.copy()

    def f2(x: float) -> str:
        return "" if pd.isna(x) else f"{x:.2f}"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-model consistency by prompt mode: pairwise agreement and hard-pattern overlap.}",
        r"\label{tab:cross-model-consistency-overview}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Prompt & Mean Spearman (raw) & Mean Spearman (resid.) & Mean overlap@" + str(k_percent) + r" & Universal hard \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"{r['prompt_mode']} & {f2(r['mean_pairwise_spearman_raw'])} & "
            f"{f2(r['mean_pairwise_spearman_resid'])} & {f2(r['mean_overlap_at_k'])} & "
            f"{int(r['n_universal_hard_units'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines))


def to_tex_universal(df: pd.DataFrame, out: Path, max_rows: int = 12) -> None:
    if df.empty:
        out.write_text("% no universal hard units at selected threshold\n")
        return
    d = df.copy().sort_values(["prompt_mode", "prevalence", "mean_accuracy_pct"], ascending=[True, False, True]).head(max_rows)
    d["schema_label"] = d["pattern_family"] + " | " + d["direction"] + " | " + d["predicate"]

    def f2(x: float) -> str:
        return "" if pd.isna(x) else f"{x:.2f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Most recurrent hard schema units (bottom-20\% accuracy) across models.}",
        r"\label{tab:cross-model-universal-hard}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Prompt & Schema unit & Hard models & Prevalence & Mean acc. (\%) \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"{r['prompt_mode']} & {r['schema_label']} & {int(r['n_models_hard'])}/{int(r['n_models_total'])} & "
            f"{f2(100.0 * r['prevalence'])} & {f2(r['mean_accuracy_pct'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out.write_text("\n".join(lines))


def build_draft(
    summary: pd.DataFrame,
    rho_raw: pd.DataFrame,
    rho_resid: pd.DataFrame,
    overlap: pd.DataFrame,
    universal: pd.DataFrame,
    min_unit_n: int,
    min_common_units: int,
    bottom_k_frac: float,
    universal_threshold: float,
    out: Path,
) -> None:
    k_pct = int(round(100.0 * bottom_k_frac))

    def row(prompt: str) -> pd.Series:
        s = summary[summary["prompt_mode"] == prompt]
        return s.iloc[0] if not s.empty else pd.Series(dtype=float)

    sf = row("few")
    sz = row("zero")
    all_raw = float(rho_raw["spearman_rho"].mean()) if not rho_raw.empty else np.nan
    all_res = float(rho_resid["spearman_rho"].mean()) if not rho_resid.empty else np.nan
    all_ov = overlap[np.isclose(overlap["bottom_k_frac"], bottom_k_frac)]
    all_ov_mean = float(all_ov["overlap_at_k"].mean()) if not all_ov.empty else np.nan

    # Examples of universal hard units (if any), split by prompt.
    def examples(prompt: str, n: int = 2) -> str:
        if universal.empty:
            return ""
        sub = universal[universal["prompt_mode"] == prompt].copy()
        if sub.empty:
            return ""
        sub = sub.sort_values(["prevalence", "mean_accuracy_pct"], ascending=[False, True]).head(n)
        labels = [f"{r.pattern_family}|{r.direction}|{r.predicate}" for r in sub.itertuples(index=False)]
        return ", ".join(labels)

    ex_f = examples("few")
    ex_z = examples("zero")

    lines = [
        r"\paragraph{Cross-model consistency of schema difficulty.}",
        r"To assess whether schema difficulty is structural or model-specific, we compare model-level accuracy profiles over shared schema units.",
        rf"Hardness is defined as low schema-unit accuracy; in the hard-set analysis, a unit is hard for a model/prompt if it falls in that model's bottom-{k_pct}\% by accuracy.",
        r"Each schema unit is defined as (\textit{pattern family}, \textit{direction}, \textit{predicate}), and we run the analysis separately for few-shot and zero-shot prompts.",
        (
            rf"We first aggregate accuracy at schema-unit level for each model (weighted by QA counts), "
            rf"retaining units with at least {min_unit_n} QA instances per model/prompt."
        ),
        (
            rf"For each prompt mode, we compute pairwise Spearman correlations of schema-unit accuracies across model pairs "
            rf"(requiring at least {min_common_units} shared units)."
        ),
        r"To reduce confounding from structure and prominence, we repeat the same consistency analysis on residualized accuracy,",
        r"where residuals are obtained from a weighted model controlling for support ($\log_{10}(sup)$), cardinality, prominence quartile, direction, family, prompt mode, and model.",
        (
            rf"We also quantify agreement on hard cases using bottom-{k_pct}\% overlap: for each model, we rank schema units by accuracy, "
            rf"take the lowest {k_pct}\%, and compute pairwise overlap@k and Jaccard."
        ),
        (
            rf"Finally, we identify universal hard units as those appearing in the bottom-{k_pct}\% set of at least "
            rf"{int(round(100 * universal_threshold))}\% of models."
        ),
        "",
        (
            rf"Cross-model agreement is substantial overall (mean pairwise Spearman raw={all_raw:.2f}, residual={all_res:.2f}), "
            rf"and remains visible in hard-case overlap (mean overlap@{k_pct}={all_ov_mean:.2f})."
        ),
        (
            rf"In few-shot, agreement is stronger (mean raw Spearman={sf.get('mean_pairwise_spearman_raw', np.nan):.2f}; "
            rf"mean residual Spearman={sf.get('mean_pairwise_spearman_resid', np.nan):.2f}; "
            rf"mean overlap@{k_pct}={sf.get('mean_overlap_at_k', np.nan):.2f}) than in zero-shot "
            rf"(raw={sz.get('mean_pairwise_spearman_raw', np.nan):.2f}; residual={sz.get('mean_pairwise_spearman_resid', np.nan):.2f}; "
            rf"overlap@{k_pct}={sz.get('mean_overlap_at_k', np.nan):.2f})."
        ),
    ]

    if ex_f:
        lines.append(
            rf"Examples of recurrent hard units in few-shot include: {ex_f}."
        )
    if ex_z:
        lines.append(
            rf"In zero-shot, recurrent hard units include: {ex_z}."
        )

    lines += [
        r"These results support a mixed picture: part of schema difficulty is shared across models (structural stress tests),",
        r"while the remaining variance is model-specific, consistent with differences in training data and architecture.",
        "",
        r"Table~\ref{tab:cross-model-consistency-overview} reports the main consistency metrics,",
        r"and Table~\ref{tab:cross-model-universal-hard} lists recurrent hard schema units.",
        "",
    ]
    out.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-model consistency analysis.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_cross_model_consistency",
    )
    parser.add_argument("--min-unit-n", type=int, default=30)
    parser.add_argument("--min-common-units", type=int, default=10)
    parser.add_argument("--bottom-k-fracs", type=str, default="0.10,0.20,0.30")
    parser.add_argument("--target-bottom-k-frac", type=float, default=0.20)
    parser.add_argument("--universal-threshold", type=float, default=0.70)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fracs = [float(x.strip()) for x in args.bottom_k_fracs.split(",") if x.strip()]
    if args.target_bottom_k_frac not in fracs:
        fracs.append(float(args.target_bottom_k_frac))
        fracs = sorted(set(fracs))

    cells = load_cells(args.cells_csv)
    unit_raw = aggregate_schema_unit(cells, min_unit_n=args.min_unit_n)
    unit_resid, coef = fit_controls_and_residualize(cells)
    unit_resid = unit_resid[unit_resid["n_total"] >= float(args.min_unit_n)].copy()

    rho_raw = pairwise_spearman(unit_raw, "accuracy_pct", min_common_units=args.min_common_units)
    rho_resid = pairwise_spearman(unit_resid, "resid_accuracy_pct", min_common_units=args.min_common_units)

    overlap, hard_sets = pairwise_bottomk_overlap(unit_raw, fracs)

    prev, universal, specific = hard_unit_prevalence(
        unit_tbl=unit_raw,
        hard_sets=hard_sets,
        target_frac=float(args.target_bottom_k_frac),
        universal_threshold=float(args.universal_threshold),
    )

    summary_pair = (
        overlap.groupby(["prompt_mode", "bottom_k_frac"], observed=True, as_index=False)
        .agg(
            n_pairs=("jaccard", "size"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            mean_overlap_at_k=("overlap_at_k", "mean"),
            median_overlap_at_k=("overlap_at_k", "median"),
        )
        .sort_values(["prompt_mode", "bottom_k_frac"])
    )

    overview = summarize(
        unit_tbl=unit_raw,
        rho_raw=rho_raw,
        rho_resid=rho_resid,
        overlap=overlap,
        universal=universal,
        specific=specific,
        target_frac=float(args.target_bottom_k_frac),
    )

    # Persist outputs.
    unit_raw.to_csv(args.out_dir / "table_schema_unit_accuracy.csv", index=False)
    unit_resid.to_csv(args.out_dir / "table_schema_unit_residual_accuracy.csv", index=False)
    rho_raw.to_csv(args.out_dir / "table_pairwise_spearman_raw.csv", index=False)
    rho_resid.to_csv(args.out_dir / "table_pairwise_spearman_residual.csv", index=False)
    overlap.to_csv(args.out_dir / "table_pairwise_overlap_bottomk.csv", index=False)
    summary_pair.to_csv(args.out_dir / "table_pairwise_summary_by_prompt.csv", index=False)
    prev.to_csv(args.out_dir / "table_hard_unit_prevalence_k20.csv", index=False)
    universal.to_csv(args.out_dir / "table_universal_hard_units_k20.csv", index=False)
    specific.to_csv(args.out_dir / "table_model_specific_hard_units_k20.csv", index=False)
    overview.to_csv(args.out_dir / "table_cross_model_overview.csv", index=False)
    coef.to_csv(args.out_dir / "table_glm_controls_coefficients.csv", index=False)

    to_tex_overview(
        overview,
        out=args.out_dir / "paper_table_cross_model_overview.tex",
        k_percent=int(round(100.0 * args.target_bottom_k_frac)),
    )
    to_tex_universal(
        universal,
        out=args.out_dir / "paper_table_cross_model_universal_hard.tex",
        max_rows=12,
    )
    build_draft(
        summary=overview,
        rho_raw=rho_raw,
        rho_resid=rho_resid,
        overlap=overlap,
        universal=universal,
        min_unit_n=args.min_unit_n,
        min_common_units=args.min_common_units,
        bottom_k_frac=float(args.target_bottom_k_frac),
        universal_threshold=float(args.universal_threshold),
        out=args.out_dir / "paper_draft_cross_model_consistency_section.tex",
    )

    print(f"[info] rows in cells: {len(cells):,}")
    print(f"[info] schema-unit rows (raw): {len(unit_raw):,}")
    print(f"[info] schema-unit rows (resid): {len(unit_resid):,}")
    print(f"[info] pairwise rho rows (raw/resid): {len(rho_raw):,}/{len(rho_resid):,}")
    print(f"[info] overlap rows: {len(overlap):,}")
    print(f"[info] universal hard units (k={args.target_bottom_k_frac:.2f}): {len(universal):,}")
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
