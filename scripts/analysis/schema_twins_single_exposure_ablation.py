#!/usr/bin/env python3
"""
Schema-twins single-only exposure ablation.

Goal
----
Evaluate whether support frequency (log10(sup)) explains within-family
predicate performance differences when focusing only on single-cardinality
relations.

Models (within each family x direction x prompt):
  M0: acc ~ C(pr_quartile) + C(model_name)
  M1: acc ~ C(pr_quartile) + C(model_name) + log10_sup

Binomial GLM with freq_weights=n (stratum-level data).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2


Q_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_LEVELS = ["SOs", "SsO"]
PROMPT_LEVELS = ["few", "zero"]
GROUP = ["pattern_family", "direction", "prompt_mode"]
GROUP_MODEL = ["pattern_family", "direction", "prompt_mode", "model_name"]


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
    need = [
        "pattern_family",
        "direction",
        "prompt_mode",
        "model_name",
        "predicate",
        "sup",
        "card_class",
        "pr_quartile",
        "n",
        "acc",
    ]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in {path}: {miss}")

    df = df.copy()
    df["pattern_family"] = df["pattern_family"].astype(str).str.strip()
    df["pattern_family"] = df["pattern_family"].str.replace("Televisionshow", "TelevisionShow", regex=False)
    df["prompt_mode"] = df["prompt_mode"].map(canon_prompt_mode)
    df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df = df.dropna(subset=["sup", "n", "acc", "predicate", "pattern_family", "direction", "prompt_mode", "pr_quartile"])
    df = df[(df["sup"] > 0) & (df["n"] > 0)]

    df["log10_sup"] = np.log10(df["sup"].astype(float))
    df["accuracy_pct"] = 100.0 * df["acc"]
    df = df[df["card_class"].astype(str) == "single"].copy()

    df["pr_quartile"] = pd.Categorical(df["pr_quartile"], categories=Q_LEVELS, ordered=True)
    df["direction"] = pd.Categorical(df["direction"], categories=DIRECTION_LEVELS, ordered=True)
    df["prompt_mode"] = pd.Categorical(df["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    df = df.dropna(subset=["pr_quartile", "direction", "prompt_mode"])
    return df


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    den = float(w.sum())
    if den <= 0:
        return float("nan")
    return float((x * w).sum() / den)


def standardized_predicate_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Single-only standardization over PR quartiles inside each
    (family, direction, prompt, model):
      - pooled PR weights over available rows in the group
      - predicate adjusted accuracy = weighted mean over PR quartiles
    """
    rows: List[Dict] = []
    for keys, g in df.groupby(GROUP_MODEL, observed=True, sort=False):
        if g["predicate"].nunique() < 2:
            continue
        wq = g.groupby("pr_quartile", observed=True)["n"].sum().reset_index(name="n_pool")
        if wq.empty or float(wq["n_pool"].sum()) <= 0:
            continue
        wq["w"] = wq["n_pool"] / wq["n_pool"].sum()

        for pred, gp in g.groupby("predicate", observed=True, sort=False):
            m = gp.merge(wq[["pr_quartile", "w"]], on="pr_quartile", how="inner")
            if m.empty:
                continue
            rows.append(
                {
                    "pattern_family": keys[0],
                    "direction": keys[1],
                    "prompt_mode": keys[2],
                    "model_name": keys[3],
                    "predicate": pred,
                    "sup": float(gp["sup"].iloc[0]),
                    "log10_sup": float(gp["log10_sup"].iloc[0]),
                    "adj_accuracy_pct": float((m["accuracy_pct"] * m["w"]).sum()),
                    "n_total": int(gp["n"].sum()),
                    "n_cells": int(len(gp)),
                }
            )
    return pd.DataFrame(rows)


def compute_gaps(adj_pred: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for keys, g in adj_pred.groupby(GROUP_MODEL, observed=True, sort=False):
        if g["predicate"].nunique() < 2:
            continue
        gs = g.sort_values("adj_accuracy_pct", ascending=False)
        best = gs.iloc[0]
        worst = gs.iloc[-1]
        rows.append(
            {
                "pattern_family": keys[0],
                "direction": keys[1],
                "prompt_mode": keys[2],
                "model_name": keys[3],
                "best_predicate": best["predicate"],
                "best_adj_acc_pct": float(best["adj_accuracy_pct"]),
                "worst_predicate": worst["predicate"],
                "worst_adj_acc_pct": float(worst["adj_accuracy_pct"]),
                "gap_pp": float(best["adj_accuracy_pct"] - worst["adj_accuracy_pct"]),
                "n_predicates": int(g["predicate"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def p10_p90_contrast(fit, g: pd.DataFrame, p10: float, p90: float) -> Dict[str, float]:
    base = g.copy()
    base["log10_sup"] = p10
    pred10 = fit.predict(base)
    base["log10_sup"] = p90
    pred90 = fit.predict(base)
    w = g["n"]
    acc10 = weighted_mean(pd.Series(pred10, index=g.index) * 100.0, w)
    acc90 = weighted_mean(pd.Series(pred90, index=g.index) * 100.0, w)
    return {"pred_acc_p10": acc10, "pred_acc_p90": acc90, "pred_delta_p90_minus_p10_pp": acc90 - acc10}


def fit_incremental_models(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for keys, g in df.groupby(GROUP, observed=True, sort=False):
        g = g.copy()
        n_pred = int(g["predicate"].nunique())
        if n_pred < 3:
            # Need enough predicate support variability for a meaningful exposure slope.
            continue
        if g["log10_sup"].nunique() < 3:
            continue

        # Keep finite rows only.
        g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["acc", "n", "log10_sup", "pr_quartile", "model_name"])
        if g.empty:
            continue

        formula0 = "acc ~ C(pr_quartile) + C(model_name)"
        formula1 = "acc ~ C(pr_quartile) + C(model_name) + log10_sup"

        try:
            m0 = smf.glm(
                formula0,
                data=g,
                family=sm.families.Binomial(),
                freq_weights=g["n"],
            ).fit()
            m1 = smf.glm(
                formula1,
                data=g,
                family=sm.families.Binomial(),
                freq_weights=g["n"],
            ).fit()
        except Exception:
            continue

        ll0 = float(m0.llf)
        ll1 = float(m1.llf)
        delta_deviance = 2.0 * (ll1 - ll0)
        delta_df = float(m1.df_model - m0.df_model)
        p_lrt = float(chi2.sf(delta_deviance, delta_df)) if delta_df > 0 else float("nan")

        beta = float(m1.params.get("log10_sup", np.nan))
        se = float(m1.bse.get("log10_sup", np.nan))
        p_beta = float(m1.pvalues.get("log10_sup", np.nan))
        ci_lo = beta - 1.96 * se if pd.notna(beta) and pd.notna(se) else np.nan
        ci_hi = beta + 1.96 * se if pd.notna(beta) and pd.notna(se) else np.nan

        p10 = float(g["log10_sup"].quantile(0.10))
        p90 = float(g["log10_sup"].quantile(0.90))
        contrast = p10_p90_contrast(m1, g, p10, p90)

        rows.append(
            {
                "pattern_family": keys[0],
                "direction": keys[1],
                "prompt_mode": keys[2],
                "n_cells": int(len(g)),
                "n_questions": int(g["n"].sum()),
                "n_models": int(g["model_name"].nunique()),
                "n_predicates": n_pred,
                "log10_sup_min": float(g["log10_sup"].min()),
                "log10_sup_max": float(g["log10_sup"].max()),
                "log10_sup_range": float(g["log10_sup"].max() - g["log10_sup"].min()),
                "beta_log10_sup": beta,
                "se_log10_sup": se,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "p_beta": p_beta,
                "or_per_1_log10": float(math.exp(beta)) if pd.notna(beta) else np.nan,
                "delta_deviance_m1_vs_m0": float(delta_deviance),
                "delta_df": int(delta_df),
                "p_lrt": p_lrt,
                "pseudo_r2_mcf_m0": float(1.0 - m0.llf / m0.llnull),
                "pseudo_r2_mcf_m1": float(1.0 - m1.llf / m1.llnull),
                "pred_acc_p10": contrast["pred_acc_p10"],
                "pred_acc_p90": contrast["pred_acc_p90"],
                "pred_delta_p90_minus_p10_pp": contrast["pred_delta_p90_minus_p10_pp"],
            }
        )
    return pd.DataFrame(rows)


def build_overview(incr: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for split in ["overall", "few", "zero"]:
        if split == "overall":
            s = incr.copy()
            g = gaps.copy()
        else:
            s = incr[incr["prompt_mode"] == split].copy()
            g = gaps[gaps["prompt_mode"] == split].copy()
        if s.empty:
            continue
        rows.append(
            {
                "split": split,
                "n_groups_estimable": int(len(s)),
                "n_groups_beta_pos": int((s["beta_log10_sup"] > 0).sum()),
                "n_groups_beta_neg": int((s["beta_log10_sup"] < 0).sum()),
                "n_groups_beta_p_lt_0_05": int((s["p_beta"] < 0.05).sum()),
                "median_beta_log10_sup": float(s["beta_log10_sup"].median()),
                "median_pred_delta_p90_minus_p10_pp": float(s["pred_delta_p90_minus_p10_pp"].median()),
                "median_model_level_predicate_gap_pp": float(g["gap_pp"].median()) if not g.empty else np.nan,
                "mean_model_level_predicate_gap_pp": float(g["gap_pp"].mean()) if not g.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_direction_prompt_summary(incr: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for col, values in [("direction", DIRECTION_LEVELS), ("prompt_mode", PROMPT_LEVELS)]:
        for v in values:
            s = incr[incr[col] == v].copy()
            if s.empty:
                continue
            rows.append(
                {
                    "axis": col,
                    "level": v,
                    "n_groups_estimable": int(len(s)),
                    "n_groups_beta_pos": int((s["beta_log10_sup"] > 0).sum()),
                    "n_groups_beta_neg": int((s["beta_log10_sup"] < 0).sum()),
                    "n_groups_beta_p_lt_0_05": int((s["p_beta"] < 0.05).sum()),
                    "n_groups_pos_sig": int(((s["beta_log10_sup"] > 0) & (s["p_beta"] < 0.05)).sum()),
                    "n_groups_neg_sig": int(((s["beta_log10_sup"] < 0) & (s["p_beta"] < 0.05)).sum()),
                    "median_beta_log10_sup": float(s["beta_log10_sup"].median()),
                    "median_pred_delta_p90_minus_p10_pp": float(s["pred_delta_p90_minus_p10_pp"].median()),
                }
            )
    return pd.DataFrame(rows)


def to_tex_overview(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    t = df.copy()
    for c in [
        "median_beta_log10_sup",
        "median_pred_delta_p90_minus_p10_pp",
        "median_model_level_predicate_gap_pp",
    ]:
        t[c] = t[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Single-only schema-twins overview: exposure effect and residual predicate gaps.}",
        r"\label{tab:schema-twins-single-overview}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Split & Estimable groups & Sig. exposure groups & Med. $\beta_{\log sup}$ & Med. $\Delta$Acc(P90--P10) \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['split']} & {int(r['n_groups_estimable'])} & "
            f"{int(r['n_groups_beta_p_lt_0_05'])}/{int(r['n_groups_estimable'])} & "
            f"{r['median_beta_log10_sup']} & {r['median_pred_delta_p90_minus_p10_pp']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines))


def to_tex_direction_prompt(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    t = df.copy()

    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Single-only exposure slopes split by direction and prompt.}",
        r"\label{tab:schema-twins-single-direction-prompt}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Axis & Level & Sig. groups & Pos./Neg. sig. & Med. $\beta_{\log sup}$ & Med. $\Delta$Acc(P90--P10) \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['axis']} & {r['level']} & {int(r['n_groups_beta_p_lt_0_05'])}/{int(r['n_groups_estimable'])} & "
            f"{int(r['n_groups_pos_sig'])}/{int(r['n_groups_neg_sig'])} & {f2(r['median_beta_log10_sup'])} & "
            f"{f2(r['median_pred_delta_p90_minus_p10_pp'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines))


def to_tex_group_table(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    t = df.copy().sort_values(["prompt_mode", "pattern_family", "direction"]).reset_index(drop=True)

    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    def fp(x):
        if pd.isna(x):
            return ""
        if x < 0.001:
            return "<0.001"
        if x < 0.01:
            return "<0.01"
        return f"{x:.3f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Single-only incremental exposure test within schema families (M1 vs M0).}",
        r"\label{tab:schema-twins-single-by-group}",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Prompt & Family & Dir. & Pred. & $\beta_{\log sup}$ & $p_{\beta}$ & $\Delta$Dev & $p_{\mathrm{LRT}}$ & $\Delta$Acc(P90--P10) \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['prompt_mode']} & {r['pattern_family']} & {r['direction']} & {int(r['n_predicates'])} & "
            f"{f2(r['beta_log10_sup'])} & {fp(r['p_beta'])} & {f2(r['delta_deviance_m1_vs_m0'])} & "
            f"{fp(r['p_lrt'])} & {f2(r['pred_delta_p90_minus_p10_pp'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out.write_text("\n".join(lines))


def write_paper_draft(overview: pd.DataFrame, direction_prompt: pd.DataFrame, group_df: pd.DataFrame, out: Path) -> None:
    if overview.empty:
        out.write_text("% No estimable groups for single-only schema twins.\n")
        return

    ov = overview.set_index("split")
    o = ov.loc["overall"] if "overall" in ov.index else ov.iloc[0]
    few = ov.loc["few"] if "few" in ov.index else None
    zero = ov.loc["zero"] if "zero" in ov.index else None
    n_pos_sig = int(((group_df["beta_log10_sup"] > 0) & (group_df["p_beta"] < 0.05)).sum()) if not group_df.empty else 0
    n_neg_sig = int(((group_df["beta_log10_sup"] < 0) & (group_df["p_beta"] < 0.05)).sum()) if not group_df.empty else 0

    lines = [
        r"\paragraph{Single-only schema-twins ablation (within-family exposure).}",
        r"To isolate the setting where exposure effects are expected to be strongest, we repeat the schema-twins analysis only on \textit{single} relations.",
        r"Within each family$\times$direction$\times$prompt group, we fit two nested binomial GLMs over stratum-level correctness:",
        r"$M0$: correctness $\sim$ prominence quartile + model controls; ",
        r"$M1$: $M0$ + $\log_{10}(\mathrm{sup})$.",
        r"We then test whether adding exposure improves fit (\(\Delta\)deviance LRT) and report predictive contrasts between group-specific support deciles (P10 vs P90).",
        "",
        (
            f"Overall, {int(o['n_groups_beta_p_lt_0_05'])}/{int(o['n_groups_estimable'])} estimable groups show a significant "
            r"exposure slope (\(p<0.05\)); the median slope is "
            f"{o['median_beta_log10_sup']:.2f}, with a median P90--P10 predictive gain of {o['median_pred_delta_p90_minus_p10_pp']:.2f} pp."
        ),
        (
            f"Among significant groups, {n_pos_sig} slopes are positive and {n_neg_sig} are negative, indicating a prevalent but not universal frequency benefit."
        ),
        (
            f"Residual predicate heterogeneity remains substantial: the median model-level best-vs-worst predicate gap is "
            f"{o['median_model_level_predicate_gap_pp']:.2f} pp."
        ),
    ]
    if few is not None and zero is not None:
        lines.append(
            f"By prompt mode, significant exposure slopes appear in {int(few['n_groups_beta_p_lt_0_05'])}/{int(few['n_groups_estimable'])} "
            f"few-shot groups and {int(zero['n_groups_beta_p_lt_0_05'])}/{int(zero['n_groups_estimable'])} zero-shot groups."
        )
    if not direction_prompt.empty:
        dp = direction_prompt.set_index(["axis", "level"])
        if ("direction", "SOs") in dp.index and ("direction", "SsO") in dp.index:
            sos = dp.loc[("direction", "SOs")]
            sso = dp.loc[("direction", "SsO")]
            lines.append(
                f"The effect is direction-sensitive: median P90--P10 gain is {sos['median_pred_delta_p90_minus_p10_pp']:.2f} pp in SOs "
                f"vs {sso['median_pred_delta_p90_minus_p10_pp']:.2f} pp in SsO."
            )
    lines += [
        r"This supports a \textit{partial} within-family exposure effect for single relations, while confirming that exposure alone does not collapse predicate-level learnability differences.",
        "",
        r"Table~\ref{tab:schema-twins-single-overview} summarizes the aggregate evidence, Table~\ref{tab:schema-twins-single-direction-prompt} reports splits by direction/prompt, and Table~\ref{tab:schema-twins-single-by-group} reports group-level coefficients and contrasts.",
        "",
    ]
    out.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-only schema-twins exposure ablation.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_schema_twins_single",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_cells(args.cells_csv)
    df.to_csv(args.out_dir / "cells_single_used.csv", index=False)
    print(f"[info] single-only rows: {len(df):,}")

    adj = standardized_predicate_accuracy(df)
    gaps = compute_gaps(adj)
    incr = fit_incremental_models(df)
    overview = build_overview(incr, gaps)
    direction_prompt = build_direction_prompt_summary(incr)

    adj.to_csv(args.out_dir / "table_single_predicate_adjusted_accuracy.csv", index=False)
    gaps.to_csv(args.out_dir / "table_single_predicate_gaps_model_level.csv", index=False)
    incr.to_csv(args.out_dir / "table_single_exposure_incremental_by_group.csv", index=False)
    overview.to_csv(args.out_dir / "table_single_exposure_incremental_overview.csv", index=False)
    direction_prompt.to_csv(args.out_dir / "table_single_exposure_incremental_direction_prompt.csv", index=False)

    to_tex_overview(overview, args.out_dir / "paper_table_schema_twins_single_overview.tex")
    to_tex_direction_prompt(direction_prompt, args.out_dir / "paper_table_schema_twins_single_direction_prompt.tex")
    to_tex_group_table(incr, args.out_dir / "paper_table_schema_twins_single_by_group.tex")
    write_paper_draft(overview, direction_prompt, incr, args.out_dir / "paper_draft_schema_twins_single_section.tex")

    print(f"[info] adjusted predicate rows: {len(adj):,}")
    print(f"[info] model-level predicate gaps: {len(gaps):,}")
    print(f"[info] estimable incremental groups: {len(incr):,}")
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
