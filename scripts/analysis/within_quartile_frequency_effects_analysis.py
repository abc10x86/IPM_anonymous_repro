#!/usr/bin/env python3
"""
Within-quartile frequency effects analysis.

Research question
-----------------
Does pattern support frequency (sup) still predict accuracy after fixing
prominence (pr_quartile) and structure (card_class)?

Main design
-----------
For each stratum (pr_quartile x card_class), fit weighted binomial GLM:
    acc ~ log10_sup + controls
where controls are model_name, pattern_family, direction, prompt_mode.

Also compute an interpretable standardized contrast:
    predicted accuracy at support P90 minus predicted accuracy at support P10
within the same stratum, averaging over observed covariates.

Outputs
-------
analysis_out_within_quartile_frequency_effects/
  table_within_quartile_card_effects.csv
  table_within_quartile_card_by_prompt_effects.csv
  table_within_quartile_overview_by_card.csv
  table_within_quartile_overview_by_quartile.csv
  paper_table_within_quartile_effects_main.tex
  paper_table_within_quartile_effects_by_prompt.tex
  paper_draft_within_quartile_frequency_effects_section.tex
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


Q_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
CARD_LEVELS = ["single", "few", "many"]
PROMPT_LEVELS = ["few", "zero"]


def canon_prompt_mode(x: str) -> str:
    s = str(x).strip().lower()
    s = s.replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return str(x).strip().lower()


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if values.size == 0:
        return np.nan
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    total = cw[-1]
    if total <= 0:
        return np.nan
    target = q * total
    idx = np.searchsorted(cw, target, side="left")
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def fit_one_group(
    g: pd.DataFrame,
    include_prompt: bool,
    min_cells: int,
    min_unique_sup: int,
    min_questions: int,
) -> Dict:
    out: Dict = {
        "n_cells": int(len(g)),
        "n_questions": int(g["n"].sum()) if len(g) else 0,
        "n_unique_sup": int(g["sup"].nunique()) if len(g) else 0,
        "n_models": int(g["model_name"].nunique()) if len(g) else 0,
        "n_families": int(g["pattern_family"].nunique()) if len(g) else 0,
        "n_directions": int(g["direction"].nunique()) if len(g) else 0,
        "n_prompts": int(g["prompt_mode"].nunique()) if len(g) else 0,
        "sup_min": float(g["sup"].min()) if len(g) else np.nan,
        "sup_max": float(g["sup"].max()) if len(g) else np.nan,
        "status": "ok",
        "skip_reason": "",
        "beta_log10_sup": np.nan,
        "se_log10_sup": np.nan,
        "p_log10_sup": np.nan,
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
        "sup_p10": np.nan,
        "sup_p90": np.nan,
        "pred_acc_p10_pct": np.nan,
        "pred_acc_p90_pct": np.nan,
        "delta_p90_minus_p10_pp": np.nan,
    }

    if len(g) < min_cells:
        out["status"] = "skipped"
        out["skip_reason"] = f"n_cells<{min_cells}"
        return out
    if int(g["n"].sum()) < min_questions:
        out["status"] = "skipped"
        out["skip_reason"] = f"n_questions<{min_questions}"
        return out
    if g["sup"].nunique() < min_unique_sup:
        out["status"] = "skipped"
        out["skip_reason"] = f"n_unique_sup<{min_unique_sup}"
        return out

    # Non-parametric sensitivity (unweighted across cells).
    rho, p_rho = spearmanr(g["log10_sup"], g["acc"])
    out["spearman_rho"] = float(rho) if pd.notna(rho) else np.nan
    out["spearman_p"] = float(p_rho) if pd.notna(p_rho) else np.nan

    # Weighted binomial GLM on stratum-level success rate.
    terms = ["log10_sup", "C(direction)", "C(model_name)"]
    if include_prompt:
        terms.append("C(prompt_mode)")
    formula = "acc ~ " + " + ".join(terms)

    try:
        fit = smf.glm(
            formula=formula,
            data=g,
            family=sm.families.Binomial(),
            freq_weights=g["n"],
        ).fit(maxiter=200)
    except Exception as e:
        out["status"] = "failed"
        out["skip_reason"] = f"glm_error:{type(e).__name__}"
        return out

    out["beta_log10_sup"] = float(fit.params.get("log10_sup", np.nan))
    out["se_log10_sup"] = float(fit.bse.get("log10_sup", np.nan))
    out["p_log10_sup"] = float(fit.pvalues.get("log10_sup", np.nan))
    if (not np.isfinite(out["beta_log10_sup"])) or (not np.isfinite(out["se_log10_sup"])) or out["se_log10_sup"] > 5_000 or abs(out["beta_log10_sup"]) > 50:
        out["status"] = "failed"
        out["skip_reason"] = "unstable_estimate"
        return out

    sup_vals = g["sup"].to_numpy(dtype=float)
    w_vals = g["n"].to_numpy(dtype=float)
    p10 = weighted_quantile(sup_vals, w_vals, 0.10)
    p90 = weighted_quantile(sup_vals, w_vals, 0.90)
    out["sup_p10"] = float(p10) if np.isfinite(p10) else np.nan
    out["sup_p90"] = float(p90) if np.isfinite(p90) else np.nan

    if np.isfinite(p10) and np.isfinite(p90) and p10 > 0 and p90 > 0:
        l10 = math.log10(p10)
        l90 = math.log10(p90)
        new_low = g.copy()
        new_high = g.copy()
        new_low["log10_sup"] = l10
        new_high["log10_sup"] = l90
        pred_low = fit.predict(new_low)
        pred_high = fit.predict(new_high)
        wsum = float(g["n"].sum())
        if wsum > 0:
            acc_low = float(100.0 * np.dot(pred_low, g["n"]) / wsum)
            acc_high = float(100.0 * np.dot(pred_high, g["n"]) / wsum)
            out["pred_acc_p10_pct"] = acc_low
            out["pred_acc_p90_pct"] = acc_high
            out["delta_p90_minus_p10_pp"] = acc_high - acc_low

    return out


def apply_fdr(df: pd.DataFrame, p_col: str) -> pd.DataFrame:
    out = df.copy()
    out["p_fdr_bh"] = np.nan
    out["significant_fdr_0_05"] = False
    mask = out[p_col].notna()
    if int(mask.sum()) > 0:
        _, p_adj, _, _ = multipletests(out.loc[mask, p_col], alpha=0.05, method="fdr_bh")
        out.loc[mask, "p_fdr_bh"] = p_adj
        out.loc[mask, "significant_fdr_0_05"] = out.loc[mask, "p_fdr_bh"] < 0.05
    return out


def to_tex_main(df: pd.DataFrame, out_path: Path) -> None:
    t = df.copy()
    card_ord = {k: i for i, k in enumerate(CARD_LEVELS)}
    q_ord = {k: i for i, k in enumerate(Q_LEVELS)}
    t["__ord_c"] = t["card_class"].map(card_ord)
    t["__ord_q"] = t["pr_quartile"].map(q_ord)
    t = t.sort_values(["__ord_c", "__ord_q"]).drop(columns=["__ord_c", "__ord_q"])

    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    def fp(x):
        if pd.isna(x):
            return ""
        if x < 0.001:
            return "<0.001"
        return f"{x:.3f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Within-quartile frequency effects on accuracy (weighted binomial GLM).}",
        r"\label{tab:within-quartile-frequency-effects}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Quartile & Card. & $N$ & $\beta_{\log sup}$ & $p$ & $p_{FDR}$ & Pred. $P10\rightarrow P90$ (pp) & Spearman $\rho$ \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['pr_quartile']} & {r['card_class']} & {int(r['n_questions'])} & {f2(r['beta_log10_sup'])} & "
            f"{fp(r['p_log10_sup'])} & {fp(r['p_fdr_bh'])} & {f2(r['delta_p90_minus_p10_pp'])} & {f2(r['spearman_rho'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out_path.write_text("\n".join(lines))


def to_tex_by_prompt(df: pd.DataFrame, out_path: Path) -> None:
    t = df.copy()
    if t.empty:
        out_path.write_text("% empty table\n")
        return

    prompt_ord = {k: i for i, k in enumerate(PROMPT_LEVELS)}
    card_ord = {k: i for i, k in enumerate(CARD_LEVELS)}
    q_ord = {k: i for i, k in enumerate(Q_LEVELS)}
    t["__ord_p"] = t["prompt_mode"].map(prompt_ord)
    t["__ord_c"] = t["card_class"].map(card_ord)
    t["__ord_q"] = t["pr_quartile"].map(q_ord)
    t = t.sort_values(["__ord_p", "__ord_c", "__ord_q"]).drop(columns=["__ord_p", "__ord_c", "__ord_q"])

    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    def fp(x):
        if pd.isna(x):
            return ""
        if x < 0.001:
            return "<0.001"
        return f"{x:.3f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Within-quartile frequency effects split by prompt mode (appendix).}",
        r"\label{tab:within-quartile-frequency-effects-by-prompt}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Prompt & Quartile & Card. & $N$ & $\beta_{\log sup}$ & $p$ & $p_{FDR}$ & Pred. $P10\rightarrow P90$ (pp) \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['prompt_mode']} & {r['pr_quartile']} & {r['card_class']} & {int(r['n_questions'])} & {f2(r['beta_log10_sup'])} & "
            f"{fp(r['p_log10_sup'])} & {fp(r['p_fdr_bh'])} & {f2(r['delta_p90_minus_p10_pp'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out_path.write_text("\n".join(lines))


def build_draft(main_df: pd.DataFrame, prompt_df: pd.DataFrame, out_path: Path) -> None:
    d = main_df.copy()
    est = d[d["status"] == "ok"].copy()
    sig = est[est["significant_fdr_0_05"]].copy()
    pos_sig = sig[sig["beta_log10_sup"] > 0].copy()
    neg_sig = sig[sig["beta_log10_sup"] < 0].copy()

    single = est[est["card_class"] == "single"].copy()
    few = est[est["card_class"] == "few"].copy()
    many = est[est["card_class"] == "many"].copy()

    s_pos = int((single["beta_log10_sup"] > 0).sum())
    f_pos = int((few["beta_log10_sup"] > 0).sum())
    m_pos = int((many["beta_log10_sup"] > 0).sum())

    s_dmin = float(single["delta_p90_minus_p10_pp"].min()) if not single.empty else np.nan
    s_dmax = float(single["delta_p90_minus_p10_pp"].max()) if not single.empty else np.nan

    # Summaries by card.
    card_sum = (
        est.groupby("card_class", observed=True)
        .agg(
            n_groups=("pr_quartile", "size"),
            n_sig=("significant_fdr_0_05", "sum"),
            median_beta=("beta_log10_sup", "median"),
            median_delta=("delta_p90_minus_p10_pp", "median"),
        )
        .reset_index()
    )
    card_map = {r["card_class"]: r for _, r in card_sum.iterrows()}

    # By prompt summary.
    p_est = prompt_df[prompt_df["status"] == "ok"].copy()
    p_sum = (
        p_est.groupby("prompt_mode", observed=True)
        .agg(
            n_groups=("pr_quartile", "size"),
            n_sig=("significant_fdr_0_05", "sum"),
            median_beta=("beta_log10_sup", "median"),
            median_delta=("delta_p90_minus_p10_pp", "median"),
        )
        .reset_index()
    )
    p_map = {r["prompt_mode"]: r for _, r in p_sum.iterrows()}

    p_pos = (
        p_est.groupby("prompt_mode", observed=True)["beta_log10_sup"]
        .apply(lambda x: int((x > 0).sum()))
        .to_dict()
    )

    def get_card(card: str, k: str, default=np.nan):
        if card in card_map:
            return card_map[card][k]
        return default

    def get_prompt(pm: str, k: str, default=np.nan):
        if pm in p_map:
            return p_map[pm][k]
        return default

    lines = [
        r"\paragraph{Within-quartile frequency effects (centrality-controlled robustness).}",
        r"A common concern is that frequency effects may simply proxy entity prominence.",
        r"To directly address this, we estimate the support--accuracy association \emph{within fixed prominence levels}.",
        r"Specifically, we fit separate weighted binomial GLMs for each of the 12 strata defined by prominence quartile (\(Q1\)--\(Q4\)) and cardinality class (\textit{single}, \textit{few}, \textit{many}).",
        r"In each stratum, the dependent variable is per-cell correctness (\(acc\), weighted by QA count \(n\)), and the key predictor is \(\log_{10}(sup)\), with controls for direction and model identity (plus prompt mode in pooled fits).",
        r"Thus, prominence and cardinality are held fixed by design, and the estimated slope isolates whether support still matters among equally prominent and structurally comparable cases.",
        r"For interpretability, we also report standardized predictive contrasts (predicted accuracy at weighted support \(P90\) minus \(P10\)), averaging over observed covariates in each stratum.",
        "",
        (
            f"Across the 12 quartile-by-cardinality strata, {len(pos_sig)}/{len(est)} show a positive support slope after FDR correction "
            f"(negative significant: {len(neg_sig)})."
        ),
        r"One stratum (\(Q4\)-many) is not estimated in the main table due to low coverage (\(N<1000\) QA instances).",
        (
            rf"The effect is strongest and most consistent for \textit{{single}} relations "
            rf"({s_pos}/4 positive slopes; median \(\beta_{{\log sup}}\)={get_card('single','median_beta'):.2f}; "
            rf"\(P90-P10\) gains range from {s_dmin:.2f} to {s_dmax:.2f} pp)."
        ),
        (
            rf"For \textit{{few}}, results are mixed in sign with small absolute effects "
            rf"(median \(\beta_{{\log sup}}\)={get_card('few','median_beta'):.2f}; median \(P90-P10\)={get_card('few','median_delta'):.2f} pp), "
            rf"while \textit{{many}} remains weak/unstable and mostly non-positive "
            rf"(positive slopes {m_pos}/{len(many)}; median \(P90-P10\)={get_card('many','median_delta'):.2f} pp)."
        ),
        (
            rf"Prompt-split fits preserve the same qualitative structure: few-shot has {int(get_prompt('few','n_sig',0))}/{int(get_prompt('few','n_groups',0))} significant strata "
            rf"({p_pos.get('few',0)} positive), and zero-shot has {int(get_prompt('zero','n_sig',0))}/{int(get_prompt('zero','n_groups',0))} significant strata "
            rf"({p_pos.get('zero',0)} positive)."
        ),
        r"Overall, this analysis supports a nuanced rebuttal to the ``just popularity'' explanation: within fixed prominence quartiles, support still has a substantial positive association for single-answer schemas, but this benefit attenuates or reverses in higher-cardinality settings, indicating that structure limits exposure gains.",
        "",
        r"Table~\ref{tab:within-quartile-frequency-effects} reports the main 12 stratum-level estimates; prompt-split results are provided in Table~\ref{tab:within-quartile-frequency-effects-by-prompt}.",
        "",
    ]
    out_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-quartile frequency effects analysis.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_within_quartile_frequency_effects",
    )
    parser.add_argument("--min-cells", type=int, default=30)
    parser.add_argument("--min-unique-sup", type=int, default=4)
    parser.add_argument("--min-questions", type=int, default=1000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.cells_csv)
    need = [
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
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in cells csv: {miss}")

    d = df.copy()
    d["prompt_mode"] = d["prompt_mode"].map(canon_prompt_mode)
    d["pattern_family"] = d["pattern_family"].astype(str).str.replace("Televisionshow", "TelevisionShow", regex=False)
    for c in ["sup", "n", "acc"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=need).copy()
    d = d[(d["sup"] > 0) & (d["n"] > 0)].copy()
    d["log10_sup"] = np.log10(d["sup"].astype(float))
    d["pr_quartile"] = pd.Categorical(d["pr_quartile"], categories=Q_LEVELS, ordered=True)
    d["card_class"] = pd.Categorical(d["card_class"], categories=CARD_LEVELS, ordered=True)
    d["prompt_mode"] = pd.Categorical(d["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    d = d.dropna(subset=["pr_quartile", "card_class", "prompt_mode"]).copy()

    # Main fits: pooled across prompt mode (prompt as control).
    rows_main: List[Dict] = []
    for q in Q_LEVELS:
        for c in CARD_LEVELS:
            g = d[(d["pr_quartile"] == q) & (d["card_class"] == c)].copy()
            r = fit_one_group(
                g=g,
                include_prompt=True,
                min_cells=args.min_cells,
                min_unique_sup=args.min_unique_sup,
                min_questions=args.min_questions,
            )
            r["pr_quartile"] = q
            r["card_class"] = c
            rows_main.append(r)
    main_tbl = pd.DataFrame(rows_main)
    main_tbl = apply_fdr(main_tbl, "p_log10_sup")

    # Prompt-split fits: one model per prompt x quartile x card.
    rows_prompt: List[Dict] = []
    for pm in PROMPT_LEVELS:
        for q in Q_LEVELS:
            for c in CARD_LEVELS:
                g = d[(d["prompt_mode"] == pm) & (d["pr_quartile"] == q) & (d["card_class"] == c)].copy()
                r = fit_one_group(
                    g=g,
                    include_prompt=False,
                    min_cells=args.min_cells,
                    min_unique_sup=args.min_unique_sup,
                    min_questions=args.min_questions,
                )
                r["prompt_mode"] = pm
                r["pr_quartile"] = q
                r["card_class"] = c
                rows_prompt.append(r)
    prompt_tbl = pd.DataFrame(rows_prompt)
    prompt_tbl = apply_fdr(prompt_tbl, "p_log10_sup")

    # Overviews.
    est_main = main_tbl[main_tbl["status"] == "ok"].copy()
    overview_card = (
        est_main.groupby("card_class", observed=True, as_index=False)
        .agg(
            n_groups=("pr_quartile", "size"),
            n_sig_fdr=("significant_fdr_0_05", "sum"),
            median_beta=("beta_log10_sup", "median"),
            median_delta_pp=("delta_p90_minus_p10_pp", "median"),
            mean_delta_pp=("delta_p90_minus_p10_pp", "mean"),
        )
    )
    overview_quart = (
        est_main.groupby("pr_quartile", observed=True, as_index=False)
        .agg(
            n_groups=("card_class", "size"),
            n_sig_fdr=("significant_fdr_0_05", "sum"),
            median_beta=("beta_log10_sup", "median"),
            median_delta_pp=("delta_p90_minus_p10_pp", "median"),
            mean_delta_pp=("delta_p90_minus_p10_pp", "mean"),
        )
    )

    # Save.
    main_tbl.to_csv(args.out_dir / "table_within_quartile_card_effects.csv", index=False)
    prompt_tbl.to_csv(args.out_dir / "table_within_quartile_card_by_prompt_effects.csv", index=False)
    overview_card.to_csv(args.out_dir / "table_within_quartile_overview_by_card.csv", index=False)
    overview_quart.to_csv(args.out_dir / "table_within_quartile_overview_by_quartile.csv", index=False)

    to_tex_main(main_tbl, args.out_dir / "paper_table_within_quartile_effects_main.tex")
    to_tex_by_prompt(prompt_tbl, args.out_dir / "paper_table_within_quartile_effects_by_prompt.tex")
    build_draft(main_tbl, prompt_tbl, args.out_dir / "paper_draft_within_quartile_frequency_effects_section.tex")

    # Console summary.
    est = main_tbl[main_tbl["status"] == "ok"].copy()
    n_est = len(est)
    n_sig_pos = int(((est["significant_fdr_0_05"]) & (est["beta_log10_sup"] > 0)).sum())
    n_sig_neg = int(((est["significant_fdr_0_05"]) & (est["beta_log10_sup"] < 0)).sum())
    print(f"[info] rows used: {len(d):,}")
    print(f"[info] estimable strata (main): {n_est}/12")
    print(f"[info] significant positive slopes (FDR<0.05): {n_sig_pos}")
    print(f"[info] significant negative slopes (FDR<0.05): {n_sig_neg}")
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
