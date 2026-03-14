#!/usr/bin/env python3
"""
Pattern-level decomposition with Binomial GLM (cluster-robust SE).

Goal:
  Decompose correctness into exposure (support frequency), structure
  (cardinality + direction), and prominence controls.

Input (default):
  analysis_out_decomposition/cells.csv

Outputs (default dir):
  analysis_out_decomposition_glm/
    - coefficients_*.csv
    - contrasts_logfreq_by_card_*.csv
    - contrasts_direction_by_card_*.csv
    - meta_*.csv
    - table_main_effects_for_paper.csv
    - table_contrasts_for_paper.csv
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm
import statsmodels.formula.api as smf


CARD_LEVELS = ["single", "few", "many"]
QUARTILE_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_LEVELS = ["SOs", "SsO"]
PROMPT_LEVELS = ["few", "zero"]


def _safe_label(x: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", x.strip().lower())


def _require_columns(df: pd.DataFrame, cols: list[str], src: Path) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"Missing required columns in {src}: {miss}")


def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    _require_columns(
        df,
        [
            "acc",
            "n",
            "log10_sup",
            "sup",
            "card_class",
            "pr_quartile",
            "direction",
            "prompt_mode",
            "pattern_family",
            "cluster_id",
            "model_name",
            "model_family",
            "model_size",
        ],
        path,
    )

    df = df.copy()
    for c in ["acc", "n", "log10_sup", "sup"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["acc", "n", "log10_sup", "sup"])
    df = df[(df["n"] > 0) & (df["sup"] > 0)]

    # Canonical categories for stable baselines.
    df["card_class"] = pd.Categorical(df["card_class"], categories=CARD_LEVELS, ordered=True)
    df["pr_quartile"] = pd.Categorical(df["pr_quartile"], categories=QUARTILE_LEVELS, ordered=True)
    df["direction"] = pd.Categorical(df["direction"], categories=DIRECTION_LEVELS, ordered=True)
    df["prompt_mode"] = pd.Categorical(df["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    df = df.dropna(subset=["card_class", "pr_quartile", "direction", "prompt_mode"])

    return df


def _term_lookup(params_index: pd.Index, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in params_index:
            return c
    return None


def linear_contrast(fit, terms_weights: list[tuple[str, float]], label: str) -> dict[str, float | str]:
    params = fit.params
    cov = fit.cov_params()

    beta = 0.0
    var = 0.0
    used: list[tuple[str, float]] = []
    for term, w in terms_weights:
        if term not in params.index:
            continue
        used.append((term, w))
        beta += w * float(params[term])

    if not used:
        return {
            "contrast": label,
            "beta_logit": np.nan,
            "se_cluster": np.nan,
            "z": np.nan,
            "p": np.nan,
            "ci95_lo": np.nan,
            "ci95_hi": np.nan,
            "or": np.nan,
            "or_ci95_lo": np.nan,
            "or_ci95_hi": np.nan,
        }

    for t1, w1 in used:
        for t2, w2 in used:
            var += w1 * w2 * float(cov.loc[t1, t2])

    se = math.sqrt(max(var, 0.0))
    z = beta / se if se > 0 else np.nan
    p = 2 * (1 - norm.cdf(abs(z))) if se > 0 else np.nan
    lo = beta - 1.96 * se if se > 0 else np.nan
    hi = beta + 1.96 * se if se > 0 else np.nan

    return {
        "contrast": label,
        "beta_logit": beta,
        "se_cluster": se,
        "z": z,
        "p": p,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "or": math.exp(beta),
        "or_ci95_lo": math.exp(lo) if np.isfinite(lo) else np.nan,
        "or_ci95_hi": math.exp(hi) if np.isfinite(hi) else np.nan,
    }


def build_formula(model_control: str, include_prompt_term: bool) -> str:
    if model_control == "name":
        model_terms = "C(model_name)"
    else:
        model_terms = "C(model_family) + C(model_size)"

    terms = [
        "log10_sup * C(card_class)",
        "C(pr_quartile)",
        "C(direction) * C(card_class)",
        model_terms,
        "C(pattern_family)",
    ]
    if include_prompt_term:
        terms.append("C(prompt_mode)")
    return "acc ~ " + " + ".join(terms)


def fit_one(df: pd.DataFrame, label: str, out_dir: Path, model_control: str, include_prompt_term: bool) -> None:
    formula = build_formula(model_control=model_control, include_prompt_term=include_prompt_term)

    fit = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial(),
        var_weights=df["n"].astype(float),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["cluster_id"]},
        maxiter=200,
    )

    # Full coefficient table.
    coeff = pd.DataFrame(
        {
            "term": fit.params.index,
            "coef_logit": fit.params.values,
            "se_cluster": fit.bse.values,
            "z": fit.tvalues.values,
            "p": fit.pvalues.values,
        }
    )
    coeff["ci95_lo"] = coeff["coef_logit"] - 1.96 * coeff["se_cluster"]
    coeff["ci95_hi"] = coeff["coef_logit"] + 1.96 * coeff["se_cluster"]
    coeff["or"] = np.exp(coeff["coef_logit"])
    coeff["or_ci95_lo"] = np.exp(coeff["ci95_lo"])
    coeff["or_ci95_hi"] = np.exp(coeff["ci95_hi"])
    coeff.to_csv(out_dir / f"coefficients_{label}.csv", index=False)

    # Meta.
    llf = float(fit.llf)
    llnull = float(fit.llnull) if np.isfinite(fit.llnull) else np.nan
    pseudo_r2_mcfadden = 1.0 - (llf / llnull) if np.isfinite(llnull) and llnull != 0 else np.nan
    meta = pd.DataFrame(
        [
            {
                "label": label,
                "formula": formula,
                "model_control": model_control,
                "n_cells": int(len(df)),
                "n_questions_weighted": int(df["n"].sum()),
                "n_clusters": int(df["cluster_id"].nunique()),
                "llf": llf,
                "llnull": llnull,
                "pseudo_r2_mcfadden": pseudo_r2_mcfadden,
                "aic": float(fit.aic),
                "bic_deviance": float(fit.bic),
            }
        ]
    )
    meta.to_csv(out_dir / f"meta_{label}.csv", index=False)

    # Key contrasts: slope of log10_sup by card class.
    params_index = fit.params.index
    int_few = _term_lookup(
        params_index,
        ["log10_sup:C(card_class)[T.few]", "C(card_class)[T.few]:log10_sup"],
    )
    int_many = _term_lookup(
        params_index,
        ["log10_sup:C(card_class)[T.many]", "C(card_class)[T.many]:log10_sup"],
    )
    base_log = "log10_sup"

    rows_log = [
        linear_contrast(fit, [(base_log, 1.0)], "slope_log10sup_single"),
        linear_contrast(
            fit,
            [(base_log, 1.0)] + ([(int_few, 1.0)] if int_few else []),
            "slope_log10sup_few",
        ),
        linear_contrast(
            fit,
            [(base_log, 1.0)] + ([(int_many, 1.0)] if int_many else []),
            "slope_log10sup_many",
        ),
    ]
    log_contrasts = pd.DataFrame(rows_log)
    log_contrasts.insert(0, "label", label)
    log_contrasts.to_csv(out_dir / f"contrasts_logfreq_by_card_{label}.csv", index=False)

    # Direction effect by card class.
    dir_main = _term_lookup(
        params_index,
        ["C(direction)[T.SsO]"],
    )
    dir_x_few = _term_lookup(
        params_index,
        [
            "C(direction)[T.SsO]:C(card_class)[T.few]",
            "C(card_class)[T.few]:C(direction)[T.SsO]",
        ],
    )
    dir_x_many = _term_lookup(
        params_index,
        [
            "C(direction)[T.SsO]:C(card_class)[T.many]",
            "C(card_class)[T.many]:C(direction)[T.SsO]",
        ],
    )

    rows_dir = [
        linear_contrast(fit, ([(dir_main, 1.0)] if dir_main else []), "direction_SsO_vs_SOs_at_single"),
        linear_contrast(
            fit,
            ([(dir_main, 1.0)] if dir_main else []) + ([(dir_x_few, 1.0)] if dir_x_few else []),
            "direction_SsO_vs_SOs_at_few",
        ),
        linear_contrast(
            fit,
            ([(dir_main, 1.0)] if dir_main else []) + ([(dir_x_many, 1.0)] if dir_x_many else []),
            "direction_SsO_vs_SOs_at_many",
        ),
    ]
    dir_contrasts = pd.DataFrame(rows_dir)
    dir_contrasts.insert(0, "label", label)
    dir_contrasts.to_csv(out_dir / f"contrasts_direction_by_card_{label}.csv", index=False)

    # Standardized marginal predictions for clearer interpretation.
    def marginal_for(level_col: str, levels: list[str], tag: str) -> None:
        rows = []
        for lv in levels:
            new = df.copy()
            new[level_col] = lv
            # Keep categorical dtype/alignment stable.
            if level_col == "card_class":
                new[level_col] = pd.Categorical(new[level_col], categories=CARD_LEVELS, ordered=True)
            elif level_col == "direction":
                new[level_col] = pd.Categorical(new[level_col], categories=DIRECTION_LEVELS, ordered=True)
            elif level_col == "pr_quartile":
                new[level_col] = pd.Categorical(new[level_col], categories=QUARTILE_LEVELS, ordered=True)
            elif level_col == "prompt_mode":
                new[level_col] = pd.Categorical(new[level_col], categories=PROMPT_LEVELS, ordered=True)

            p = fit.predict(new)
            w = df["n"].astype(float)
            avg = float(np.average(p, weights=w))
            rows.append(
                {
                    "label": label,
                    "factor": level_col,
                    "level": lv,
                    "pred_accuracy_pct": 100.0 * avg,
                }
            )
        pd.DataFrame(rows).to_csv(out_dir / f"marginal_pred_{tag}_{label}.csv", index=False)

    marginal_for("card_class", CARD_LEVELS, "card")
    marginal_for("direction", DIRECTION_LEVELS, "direction")
    marginal_for("pr_quartile", QUARTILE_LEVELS, "quartile")


def build_paper_tables(out_dir: Path) -> None:
    # Main (overall) focused coefficient table.
    coeff_path = out_dir / "coefficients_overall.csv"
    if not coeff_path.exists():
        return
    coeff = pd.read_csv(coeff_path)

    keep_terms = [
        "log10_sup",
        "log10_sup:C(card_class)[T.few]",
        "log10_sup:C(card_class)[T.many]",
        "C(card_class)[T.few]",
        "C(card_class)[T.many]",
        "C(pr_quartile)[T.Q2]",
        "C(pr_quartile)[T.Q3]",
        "C(pr_quartile)[T.Q4]",
        "C(direction)[T.SsO]",
        "C(direction)[T.SsO]:C(card_class)[T.few]",
        "C(direction)[T.SsO]:C(card_class)[T.many]",
    ]
    keep = coeff[coeff["term"].isin(keep_terms)].copy()
    keep = keep.sort_values("term").reset_index(drop=True)
    keep.to_csv(out_dir / "table_main_effects_for_paper.csv", index=False)

    # Contrasts in one compact table (overall + per-prompt).
    rows = []
    for label in ["overall", "prompt_few", "prompt_zero"]:
        for kind in ["contrasts_logfreq_by_card", "contrasts_direction_by_card"]:
            p = out_dir / f"{kind}_{label}.csv"
            if p.exists():
                t = pd.read_csv(p)
                t.insert(1, "kind", kind.replace("contrasts_", ""))
                rows.append(t)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out_dir / "table_contrasts_for_paper.csv", index=False)

    # Compact one-row-per-model summary.
    summary_rows = []
    for label in ["overall", "prompt_few", "prompt_zero"]:
        p_lf = out_dir / f"contrasts_logfreq_by_card_{label}.csv"
        p_dr = out_dir / f"contrasts_direction_by_card_{label}.csv"
        p_mc = out_dir / f"marginal_pred_card_{label}.csv"
        p_md = out_dir / f"marginal_pred_direction_{label}.csv"
        if not (p_lf.exists() and p_dr.exists() and p_mc.exists() and p_md.exists()):
            continue

        lf = pd.read_csv(p_lf)
        dr = pd.read_csv(p_dr)
        mc = pd.read_csv(p_mc)
        md = pd.read_csv(p_md)

        def _val(df: pd.DataFrame, row_key: str, col: str) -> float:
            return float(df.loc[df["contrast"] == row_key, col].iloc[0])

        def _mval(df: pd.DataFrame, level: str) -> float:
            return float(df.loc[df["level"] == level, "pred_accuracy_pct"].iloc[0])

        summary_rows.append(
            {
                "label": label,
                "slope_log10sup_single_beta": _val(lf, "slope_log10sup_single", "beta_logit"),
                "slope_log10sup_single_p": _val(lf, "slope_log10sup_single", "p"),
                "slope_log10sup_few_beta": _val(lf, "slope_log10sup_few", "beta_logit"),
                "slope_log10sup_few_p": _val(lf, "slope_log10sup_few", "p"),
                "slope_log10sup_many_beta": _val(lf, "slope_log10sup_many", "beta_logit"),
                "slope_log10sup_many_p": _val(lf, "slope_log10sup_many", "p"),
                "direction_SsO_vs_SOs_single_beta": _val(dr, "direction_SsO_vs_SOs_at_single", "beta_logit"),
                "direction_SsO_vs_SOs_single_p": _val(dr, "direction_SsO_vs_SOs_at_single", "p"),
                "direction_SsO_vs_SOs_few_beta": _val(dr, "direction_SsO_vs_SOs_at_few", "beta_logit"),
                "direction_SsO_vs_SOs_few_p": _val(dr, "direction_SsO_vs_SOs_at_few", "p"),
                "direction_SsO_vs_SOs_many_beta": _val(dr, "direction_SsO_vs_SOs_at_many", "beta_logit"),
                "direction_SsO_vs_SOs_many_p": _val(dr, "direction_SsO_vs_SOs_at_many", "p"),
                "marginal_acc_single_pct": _mval(mc, "single"),
                "marginal_acc_few_pct": _mval(mc, "few"),
                "marginal_acc_many_pct": _mval(mc, "many"),
                "marginal_acc_SOs_pct": _mval(md, "SOs"),
                "marginal_acc_SsO_pct": _mval(md, "SsO"),
            }
        )

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / "table_results_summary_for_paper.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exposure/Structure/Prominence decomposition with binomial GLM.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition_glm",
    )
    parser.add_argument(
        "--model-control",
        type=str,
        default="name",
        choices=["name", "fam"],
        help="name = C(model_name); fam = C(model_family)+C(model_size)",
    )
    parser.add_argument(
        "--fit-per-prompt",
        action="store_true",
        help="Also fit separate models for few and zero prompts.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = load_cells(args.cells_csv)
    cells.to_csv(args.out_dir / "cells_used.csv", index=False)

    print(f"[info] cells: {len(cells):,}, weighted n: {int(cells['n'].sum()):,}")
    print("[info] fitting overall model...")
    fit_one(
        cells,
        label="overall",
        out_dir=args.out_dir,
        model_control=args.model_control,
        include_prompt_term=True,
    )

    if args.fit_per_prompt:
        for pmode in PROMPT_LEVELS:
            g = cells[cells["prompt_mode"] == pmode].copy()
            if g.empty:
                continue
            print(f"[info] fitting prompt={pmode} model...")
            fit_one(
                g,
                label=f"prompt_{_safe_label(pmode)}",
                out_dir=args.out_dir,
                model_control=args.model_control,
                include_prompt_term=False,
            )

    build_paper_tables(args.out_dir)
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
