#!/usr/bin/env python3
"""
Schema-twins predicate learnability analysis.

What it does:
1) Within each schema family (pattern_family x direction), compare predicates
   after matching strata distributions (cardinality x prominence quartile).
2) Compute card-matched predicate gaps (same card_class, PR-weighted).
3) Estimate support-accuracy slopes across predicates (within family).
4) Measure rank-order stability of predicate accuracies across models
   via pairwise Spearman correlations.

Input:
  - analysis_out_decomposition/cells.csv

Outputs:
  - analysis_out_schema_twins_v2/*.csv
  - analysis_out_schema_twins_v2/paper_table_schema_twins_overview.tex
  - analysis_out_schema_twins_v2/paper_table_schema_twins_by_family.tex
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


CARD_LEVELS = ["single", "few", "many"]
Q_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_LEVELS = ["SOs", "SsO"]
PROMPT_LEVELS = ["few", "zero"]

GROUP_MODEL = ["pattern_family", "direction", "prompt_mode", "model_name"]
GROUP_FAMILY = ["pattern_family", "direction", "prompt_mode"]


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
    df = df.dropna(subset=["sup", "n", "acc", "predicate", "pattern_family", "direction", "prompt_mode"])
    df = df[(df["sup"] > 0) & (df["n"] > 0)]

    df["accuracy_pct"] = 100.0 * df["acc"]
    df["log10_sup"] = np.log10(df["sup"].astype(float))

    df["card_class"] = pd.Categorical(df["card_class"], categories=CARD_LEVELS, ordered=True)
    df["pr_quartile"] = pd.Categorical(df["pr_quartile"], categories=Q_LEVELS, ordered=True)
    df["direction"] = pd.Categorical(df["direction"], categories=DIRECTION_LEVELS, ordered=True)
    df["prompt_mode"] = pd.Categorical(df["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    df = df.dropna(subset=["card_class", "pr_quartile", "direction", "prompt_mode"])

    return df


def standardized_accuracy_per_predicate(group_cells: pd.DataFrame, min_cells_per_pred: int) -> pd.DataFrame:
    """
    Standardize predicate accuracy in one (family, direction, prompt, model) group:
      - strata = card_class x pr_quartile
      - use intersection of strata across predicates (if available)
      - pooled n-weights over strata as reference
    """
    g = group_cells.copy()
    strata_cols = ["card_class", "pr_quartile"]
    preds = sorted(g["predicate"].unique())
    if len(preds) < 2:
        return pd.DataFrame()

    sets = []
    for p in preds:
        sp = g[g["predicate"] == p][strata_cols].drop_duplicates()
        sets.append(set(map(tuple, sp.values.tolist())))
    common = set.intersection(*sets) if sets else set()

    pooled = g.copy()
    if common:
        pooled = pooled[pooled[strata_cols].apply(lambda r: tuple(r.values) in common, axis=1)].copy()
    if pooled.empty:
        return pd.DataFrame()

    w_ref = pooled.groupby(strata_cols, observed=True)["n"].sum().reset_index(name="n_pool")
    w_ref["w"] = w_ref["n_pool"] / w_ref["n_pool"].sum()

    out = []
    for p in preds:
        sub = g[g["predicate"] == p].copy()
        if common:
            sub = sub[sub[strata_cols].apply(lambda r: tuple(r.values) in common, axis=1)].copy()
        if len(sub) < min_cells_per_pred:
            continue

        m = sub.merge(w_ref[strata_cols + ["w"]], on=strata_cols, how="inner")
        if m.empty:
            continue
        adj = float((m["accuracy_pct"] * m["w"]).sum())
        out.append(
            {
                "pattern_family": str(sub["pattern_family"].iloc[0]),
                "direction": str(sub["direction"].iloc[0]),
                "prompt_mode": str(sub["prompt_mode"].iloc[0]),
                "model_name": str(sub["model_name"].iloc[0]),
                "predicate": p,
                "card_class_mode": str(sub["card_class"].mode().iloc[0]),
                "sup": float(sub["sup"].iloc[0]),
                "log10_sup": float(sub["log10_sup"].iloc[0]),
                "adj_accuracy_pct": adj,
                "n_total": int(sub["n"].sum()),
                "n_cells": int(len(sub)),
                "n_common_strata": int(len(w_ref)),
                "strata_coverage": float(len(m) / len(w_ref)) if len(w_ref) else np.nan,
            }
        )
    return pd.DataFrame(out)


def card_matched_gaps(group_cells: pd.DataFrame) -> pd.DataFrame:
    """
    In one (family, direction, prompt, model), compute predicate gaps *within same card_class*.
    For each card_class:
      - aggregate predicate accuracy over PR quartiles via pooled PR weights.
      - gap = best - worst among predicates in that card class.
    """
    g = group_cells.copy()
    out = []
    for card in CARD_LEVELS:
        gc = g[g["card_class"] == card].copy()
        if gc.empty or gc["predicate"].nunique() < 2:
            continue

        wq = gc.groupby("pr_quartile", observed=True)["n"].sum().reset_index(name="n_pool")
        if wq["n_pool"].sum() <= 0:
            continue
        wq["w"] = wq["n_pool"] / wq["n_pool"].sum()

        rows = []
        for p, gp in gc.groupby("predicate", observed=True):
            m = gp.merge(wq[["pr_quartile", "w"]], on="pr_quartile", how="inner")
            if m.empty:
                continue
            acc = float((m["accuracy_pct"] * m["w"]).sum())
            rows.append((p, acc, int(gp["n"].sum())))

        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda x: x[1], reverse=True)
        best, worst = rows[0], rows[-1]
        out.append(
            {
                "pattern_family": str(gc["pattern_family"].iloc[0]),
                "direction": str(gc["direction"].iloc[0]),
                "prompt_mode": str(gc["prompt_mode"].iloc[0]),
                "model_name": str(gc["model_name"].iloc[0]),
                "card_class": card,
                "best_predicate": best[0],
                "best_acc_pct": best[1],
                "worst_predicate": worst[0],
                "worst_acc_pct": worst[1],
                "gap_pp": best[1] - worst[1],
                "n_predicates": int(len(rows)),
            }
        )
    return pd.DataFrame(out)


def within_group_predicate_wls(group_cells: pd.DataFrame) -> pd.DataFrame:
    """
    WLS inside one (family, direction, prompt, model):
      accuracy_pct ~ C(predicate) + C(card_class) + C(pr_quartile)
    Returns predicate coefficients (vs baseline predicate).
    """
    g = group_cells.copy()
    if g["predicate"].nunique() < 2:
        return pd.DataFrame()

    fit = smf.wls(
        "accuracy_pct ~ C(predicate) + C(card_class) + C(pr_quartile)",
        data=g,
        weights=g["n"],
    ).fit()

    coeffs = pd.DataFrame(
        {
            "term": fit.params.index,
            "coef": fit.params.values,
            "se": fit.bse.values,
            "t": fit.tvalues.values,
            "p": fit.pvalues.values,
            "r2": float(fit.rsquared),
            "adj_r2": float(fit.rsquared_adj),
            "n_cells": int(len(g)),
            "n_questions": int(g["n"].sum()),
            "pattern_family": str(g["pattern_family"].iloc[0]),
            "direction": str(g["direction"].iloc[0]),
            "prompt_mode": str(g["prompt_mode"].iloc[0]),
            "model_name": str(g["model_name"].iloc[0]),
        }
    )
    keep = coeffs["term"].str.startswith("C(predicate)") | (coeffs["term"] == "Intercept")
    return coeffs[keep].reset_index(drop=True)


def slope_vs_logfreq_per_group(adj_pred: pd.DataFrame) -> pd.DataFrame:
    """
    Across predicates, inside each (family, direction, prompt, model):
      adj_accuracy_pct ~ log10_sup
    """
    rows = []
    for keys, g in adj_pred.groupby(GROUP_MODEL, observed=True, sort=False):
        if g["predicate"].nunique() < 3:
            continue
        fit = smf.wls("adj_accuracy_pct ~ log10_sup", data=g, weights=g["n_total"]).fit()
        rho, p_rho = spearmanr(g["log10_sup"], g["adj_accuracy_pct"])
        rows.append(
            {
                "pattern_family": keys[0],
                "direction": keys[1],
                "prompt_mode": keys[2],
                "model_name": keys[3],
                "beta_log10_sup": float(fit.params.get("log10_sup", np.nan)),
                "se": float(fit.bse.get("log10_sup", np.nan)),
                "p_beta": float(fit.pvalues.get("log10_sup", np.nan)),
                "r2": float(fit.rsquared),
                "rho_spearman": float(rho) if pd.notna(rho) else np.nan,
                "p_spearman": float(p_rho) if pd.notna(p_rho) else np.nan,
                "n_predicates": int(g["predicate"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def pooled_family_slope(adj_pred: pd.DataFrame) -> pd.DataFrame:
    """
    Family-level slope pooled over models:
      1) weighted mean adj acc per predicate (weights=n_total)
      2) fit mean_adj_acc ~ log10_sup within each family-direction-prompt.
    """
    pred_pool = (
        adj_pred.groupby(GROUP_FAMILY + ["predicate", "log10_sup"], observed=True, as_index=False)
        .apply(
            lambda x: pd.Series(
                {
                    "adj_accuracy_pct": np.average(x["adj_accuracy_pct"], weights=x["n_total"]),
                    "n_total": x["n_total"].sum(),
                    "n_models": x["model_name"].nunique(),
                }
            )
        )
        .reset_index(drop=True)
    )

    rows = []
    for keys, g in pred_pool.groupby(GROUP_FAMILY, observed=True, sort=False):
        if g["predicate"].nunique() < 3:
            continue
        fit = smf.wls("adj_accuracy_pct ~ log10_sup", data=g, weights=g["n_total"]).fit()
        rho, p_rho = spearmanr(g["log10_sup"], g["adj_accuracy_pct"])
        rows.append(
            {
                "pattern_family": keys[0],
                "direction": keys[1],
                "prompt_mode": keys[2],
                "beta_log10_sup": float(fit.params.get("log10_sup", np.nan)),
                "se": float(fit.bse.get("log10_sup", np.nan)),
                "p_beta": float(fit.pvalues.get("log10_sup", np.nan)),
                "r2": float(fit.rsquared),
                "rho_spearman": float(rho) if pd.notna(rho) else np.nan,
                "p_spearman": float(p_rho) if pd.notna(p_rho) else np.nan,
                "n_predicates": int(g["predicate"].nunique()),
                "n_models": int(g["n_models"].max()),
            }
        )
    return pd.DataFrame(rows)


def rank_stability(adj_pred: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    For each family-direction-prompt:
      pairwise Spearman between model predicate-rankings.
    """
    out = []
    for keys, g in adj_pred.groupby(GROUP_FAMILY, observed=True, sort=False):
        pivot = g.pivot_table(index="model_name", columns="predicate", values="adj_accuracy_pct", aggfunc="mean")
        if pivot.shape[0] < 2 or pivot.shape[1] < 3:
            continue

        models = list(pivot.index)
        rhos = []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                a = pivot.loc[models[i]]
                b = pivot.loc[models[j]]
                common = a.notna() & b.notna()
                if int(common.sum()) < 3:
                    continue
                rho, _ = spearmanr(a[common], b[common])
                if pd.notna(rho):
                    rhos.append(float(rho))
        if not rhos:
            continue

        out.append(
            {
                "pattern_family": keys[0],
                "direction": keys[1],
                "prompt_mode": keys[2],
                "n_models": int(pivot.shape[0]),
                "n_predicates": int(pivot.shape[1]),
                "n_pairs": int(len(rhos)),
                "mean_pairwise_spearman": float(np.mean(rhos)),
                "median_pairwise_spearman": float(np.median(rhos)),
                "min_pairwise_spearman": float(np.min(rhos)),
                "max_pairwise_spearman": float(np.max(rhos)),
            }
        )

        safe = f"{keys[0]}_{keys[1]}_{keys[2]}"
        safe = "".join(ch if ch.isalnum() else "_" for ch in safe)
        pivot.to_csv(out_dir / f"predicate_adjacc_matrix_{safe}.csv")

    return pd.DataFrame(out)


def build_summary_tables(
    adj_pred: pd.DataFrame,
    card_gaps: pd.DataFrame,
    family_slopes: pd.DataFrame,
    stability: pd.DataFrame,
    out_dir: Path,
) -> None:
    # Top-bottom gaps over predicates (model-level).
    gap_rows = []
    for keys, g in adj_pred.groupby(GROUP_MODEL, observed=True, sort=False):
        if g["predicate"].nunique() < 2:
            continue
        gs = g.sort_values("adj_accuracy_pct", ascending=False)
        best, worst = gs.iloc[0], gs.iloc[-1]
        gap_rows.append(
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
    gaps_model = pd.DataFrame(gap_rows)
    gaps_model.to_csv(out_dir / "table_predicate_gaps_model_level.csv", index=False)

    # Aggregate card-matched gaps to family-level (across models).
    card_g_agg = (
        card_gaps.groupby(GROUP_FAMILY, observed=True, as_index=False)
        .agg(
            mean_card_matched_gap_pp=("gap_pp", "mean"),
            median_card_matched_gap_pp=("gap_pp", "median"),
            n_card_gap_rows=("gap_pp", "size"),
        )
    )

    # Aggregate top-bottom gaps to family-level.
    gap_fam = (
        gaps_model.groupby(GROUP_FAMILY, observed=True, as_index=False)
        .agg(
            mean_top_bottom_gap_pp=("gap_pp", "mean"),
            median_top_bottom_gap_pp=("gap_pp", "median"),
            n_models=("model_name", "nunique"),
            n_gap_rows=("gap_pp", "size"),
        )
    )

    # Merge core family summary.
    fam = gap_fam.merge(card_g_agg, on=GROUP_FAMILY, how="left")
    fam = fam.merge(
        stability[
            GROUP_FAMILY
            + [
                "mean_pairwise_spearman",
                "median_pairwise_spearman",
                "min_pairwise_spearman",
                "max_pairwise_spearman",
                "n_pairs",
            ]
        ],
        on=GROUP_FAMILY,
        how="left",
    )
    fam = fam.merge(
        family_slopes[GROUP_FAMILY + ["beta_log10_sup", "p_beta", "r2", "rho_spearman", "p_spearman", "n_predicates"]],
        on=GROUP_FAMILY,
        how="left",
    )
    fam = fam.sort_values(GROUP_FAMILY).reset_index(drop=True)
    fam.to_csv(out_dir / "table_schema_twins_by_family_direction_prompt.csv", index=False)

    # Compact overall/prompt summary.
    all_rows = []
    for p in ["overall", "few", "zero"]:
        if p == "overall":
            sub = fam.copy()
        else:
            sub = fam[fam["prompt_mode"] == p].copy()
        if sub.empty:
            continue
        estimable_slope = sub["p_beta"].notna()
        estimable_stability = sub["mean_pairwise_spearman"].notna()
        all_rows.append(
            {
                "split": p,
                "n_family_direction_groups": int(len(sub)),
                "n_groups_with_estimable_slope": int(estimable_slope.sum()),
                "n_groups_with_rank_stability": int(estimable_stability.sum()),
                "median_top_bottom_gap_pp": float(sub["median_top_bottom_gap_pp"].median()),
                "mean_top_bottom_gap_pp": float(sub["mean_top_bottom_gap_pp"].mean()),
                "median_card_matched_gap_pp": float(sub["median_card_matched_gap_pp"].median()),
                "mean_pairwise_spearman": float(sub.loc[estimable_stability, "mean_pairwise_spearman"].mean()),
                "median_pairwise_spearman": float(sub.loc[estimable_stability, "median_pairwise_spearman"].median()),
                "n_groups_positive_slope": int((sub.loc[estimable_slope, "beta_log10_sup"] > 0).sum()),
                "n_groups_negative_slope": int((sub.loc[estimable_slope, "beta_log10_sup"] < 0).sum()),
                "n_groups_slope_p_lt_0_05": int((sub.loc[estimable_slope, "p_beta"] < 0.05).sum()),
            }
        )
    summary = pd.DataFrame(all_rows)
    summary.to_csv(out_dir / "table_schema_twins_overview.csv", index=False)

    # LaTeX tables for paper.
    to_tex_overview(summary, out_dir / "paper_table_schema_twins_overview.tex")
    to_tex_by_family(fam, out_dir / "paper_table_schema_twins_by_family.tex")


def to_tex_overview(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    t = df.copy()
    for c in ["median_top_bottom_gap_pp", "mean_top_bottom_gap_pp", "median_card_matched_gap_pp", "mean_pairwise_spearman", "median_pairwise_spearman"]:
        t[c] = t[c].map(lambda x: f"{x:.2f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Schema-twins overview: predicate gaps, support slope direction, and rank stability.}",
        r"\label{tab:schema-twins-overview}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Split & Med. gap (pp) & Med. card-matched gap (pp) & Mean Spearman & Sig. slope groups \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['split']} & {r['median_top_bottom_gap_pp']} & {r['median_card_matched_gap_pp']} & "
            f"{r['mean_pairwise_spearman']} & {int(r['n_groups_slope_p_lt_0_05'])}/{int(r['n_groups_with_estimable_slope'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines))


def to_tex_by_family(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        out.write_text("% empty table\n")
        return
    t = df.copy()
    t = t.sort_values(["prompt_mode", "pattern_family", "direction"]).reset_index(drop=True)

    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    def fp(x):
        if pd.isna(x):
            return ""
        if x < 0.01:
            return "<0.01"
        return f"{x:.2f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Schema-twins by family/direction: adjusted predicate gaps, support slope, and ranking stability.}",
        r"\label{tab:schema-twins-by-family}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Prompt & Family & Dir. & Med. gap (pp) & Med. card-gap (pp) & Slope $\beta_{\log sup}$ & Slope $p$ & Mean Spearman \\",
        r"\midrule",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"{r['prompt_mode']} & {r['pattern_family']} & {r['direction']} & "
            f"{f2(r['median_top_bottom_gap_pp'])} & {f2(r['median_card_matched_gap_pp'])} & "
                f"{f2(r['beta_log10_sup'])} & {fp(r['p_beta'])} & {f2(r['mean_pairwise_spearman'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Schema twins predicate learnability analysis on cells.csv.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_schema_twins_v2",
    )
    parser.add_argument("--min-cells-per-pred", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = load_cells(args.cells_csv)
    cells.to_csv(args.out_dir / "cells_used.csv", index=False)
    print(f"[info] cells used: {len(cells):,}")

    # Standardized predicate accuracies + group-level WLS + card-matched gaps.
    adj_frames = []
    wls_frames = []
    card_gap_frames = []
    for _, g in cells.groupby(GROUP_MODEL, observed=True, sort=False):
        a = standardized_accuracy_per_predicate(g, min_cells_per_pred=args.min_cells_per_pred)
        if not a.empty:
            adj_frames.append(a)
        w = within_group_predicate_wls(g)
        if not w.empty:
            wls_frames.append(w)
        cg = card_matched_gaps(g)
        if not cg.empty:
            card_gap_frames.append(cg)

    adj_pred = pd.concat(adj_frames, ignore_index=True) if adj_frames else pd.DataFrame()
    wls_pred = pd.concat(wls_frames, ignore_index=True) if wls_frames else pd.DataFrame()
    card_gaps = pd.concat(card_gap_frames, ignore_index=True) if card_gap_frames else pd.DataFrame()

    adj_pred.to_csv(args.out_dir / "table_predicate_adjusted_accuracy.csv", index=False)
    wls_pred.to_csv(args.out_dir / "table_predicate_effects_wls.csv", index=False)
    card_gaps.to_csv(args.out_dir / "table_card_matched_predicate_gaps.csv", index=False)
    print(f"[info] adjusted predicate rows: {len(adj_pred):,}")
    print(f"[info] WLS coefficient rows: {len(wls_pred):,}")
    print(f"[info] card-matched gap rows: {len(card_gaps):,}")

    # Slopes and rank stability.
    slopes_model = slope_vs_logfreq_per_group(adj_pred)
    slopes_model.to_csv(args.out_dir / "table_slopes_adjacc_vs_logfreq_model_level.csv", index=False)

    slopes_family = pooled_family_slope(adj_pred)
    slopes_family.to_csv(args.out_dir / "table_slopes_adjacc_vs_logfreq_family_level.csv", index=False)

    stability = rank_stability(adj_pred, out_dir=args.out_dir)
    stability.to_csv(args.out_dir / "table_rank_stability_spearman.csv", index=False)
    print(f"[info] model-level slope rows: {len(slopes_model):,}")
    print(f"[info] family-level slope rows: {len(slopes_family):,}")
    print(f"[info] rank-stability rows: {len(stability):,}")

    # Summaries + paper tables.
    build_summary_tables(
        adj_pred=adj_pred,
        card_gaps=card_gaps,
        family_slopes=slopes_family,
        stability=stability,
        out_dir=args.out_dir,
    )
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
