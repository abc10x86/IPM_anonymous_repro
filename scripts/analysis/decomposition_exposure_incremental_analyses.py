#!/usr/bin/env python3
"""
Incremental decomposition analyses for exposure effects.

Implements three analyses:
1) Nested model comparison:
   base (no exposure) vs + absolute exposure vs + relative-within-family exposure.
2) Standardized P10->P90 support contrasts by cardinality x direction
   (overall and prompt-specific).
3) Relative exposure within family:
   tests whether within-family support position remains informative
   after controlling for absolute support and structure/prominence.

Input:
  - analysis_out_decomposition/cells.csv

Outputs:
  - analysis_out_decomposition_incremental/
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import statsmodels.api as sm
import statsmodels.formula.api as smf


CARD_LEVELS = ["single", "few", "many"]
QUARTILE_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_LEVELS = ["SOs", "SsO"]
PROMPT_LEVELS = ["few", "zero"]


def require_cols(df: pd.DataFrame, cols: list[str], src: Path) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in {src}: {miss}")


def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    require_cols(
        df,
        [
            "acc",
            "n",
            "sup",
            "log10_sup",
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
    for c in ["acc", "n", "sup", "log10_sup"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["acc", "n", "sup", "log10_sup"])
    df = df[(df["n"] > 0) & (df["sup"] > 0)]

    df["card_class"] = pd.Categorical(df["card_class"], categories=CARD_LEVELS, ordered=True)
    df["pr_quartile"] = pd.Categorical(df["pr_quartile"], categories=QUARTILE_LEVELS, ordered=True)
    df["direction"] = pd.Categorical(df["direction"], categories=DIRECTION_LEVELS, ordered=True)
    df["prompt_mode"] = pd.Categorical(df["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    df = df.dropna(subset=["card_class", "pr_quartile", "direction", "prompt_mode"])

    # Relative exposure within family (based on unique pattern clusters).
    uniq = df[["cluster_id", "pattern_family", "log10_sup"]].drop_duplicates().copy()
    fam_stats = uniq.groupby("pattern_family")["log10_sup"].agg(["mean", "std"]).reset_index()
    uniq = uniq.merge(fam_stats, on="pattern_family", how="left")
    uniq["log10_sup_wf_z"] = (uniq["log10_sup"] - uniq["mean"]) / uniq["std"].replace(0, np.nan)
    uniq["log10_sup_wf_z"] = uniq["log10_sup_wf_z"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df = df.merge(uniq[["cluster_id", "log10_sup_wf_z"]], on="cluster_id", how="left")
    df["log10_sup_wf_z"] = pd.to_numeric(df["log10_sup_wf_z"], errors="coerce").fillna(0.0)
    return df


def build_formula(model_control: str, include_prompt: bool, include_abs: bool, include_rel: bool) -> str:
    if model_control == "name":
        model_terms = "C(model_name)"
    else:
        model_terms = "C(model_family) + C(model_size)"

    terms = [
        "C(card_class)",
        "C(pr_quartile)",
        "C(direction) * C(card_class)",
        model_terms,
        "C(pattern_family)",
    ]
    if include_prompt:
        terms.append("C(prompt_mode)")
    if include_abs:
        terms.append("log10_sup * C(card_class)")
    if include_rel:
        terms.append("log10_sup_wf_z * C(card_class)")
    return "acc ~ " + " + ".join(terms)


def fit_glm(df: pd.DataFrame, formula: str, cluster_robust: bool):
    mdl = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial(),
        var_weights=df["n"].astype(float),
    )
    if cluster_robust:
        return mdl.fit(cov_type="cluster", cov_kwds={"groups": df["cluster_id"]}, maxiter=200)
    return mdl.fit(maxiter=200)


def extract_model_row(fit, label: str, model_name: str) -> dict[str, float | str]:
    llf = float(fit.llf)
    llnull = float(fit.llnull) if np.isfinite(fit.llnull) else np.nan
    pseudo_r2 = 1.0 - (llf / llnull) if np.isfinite(llnull) and llnull != 0 else np.nan
    return {
        "label": label,
        "model": model_name,
        "n_obs_cells": int(fit.nobs),
        "df_model": float(fit.df_model),
        "llf": llf,
        "aic": float(fit.aic),
        "pseudo_r2_mcfadden": pseudo_r2,
    }


def lrt_row(fit_small, fit_big) -> tuple[float, float, float]:
    lr = 2.0 * (float(fit_big.llf) - float(fit_small.llf))
    ddf = float(fit_big.df_model - fit_small.df_model)
    p = float(chi2.sf(lr, ddf)) if ddf > 0 else np.nan
    return lr, ddf, p


def _contrast(fit, terms: list[tuple[str, float]], name: str, label: str) -> dict[str, float | str]:
    params = fit.params
    cov = fit.cov_params()
    beta = 0.0
    used = []
    for t, w in terms:
        if t in params.index:
            beta += w * float(params[t])
            used.append((t, w))
    if not used:
        return {
            "label": label,
            "contrast": name,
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

    var = 0.0
    for t1, w1 in used:
        for t2, w2 in used:
            var += w1 * w2 * float(cov.loc[t1, t2])
    se = math.sqrt(max(var, 0.0))
    z = beta / se if se > 0 else np.nan
    p = 2 * (1 - norm.cdf(abs(z))) if se > 0 else np.nan
    lo = beta - 1.96 * se if se > 0 else np.nan
    hi = beta + 1.96 * se if se > 0 else np.nan
    return {
        "label": label,
        "contrast": name,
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


def _find_term(idx: pd.Index, cands: list[str]) -> str | None:
    for c in cands:
        if c in idx:
            return c
    return None


def exposure_and_direction_contrasts(fit, label: str, out_dir: Path, tag: str) -> None:
    idx = fit.params.index

    # Absolute exposure slopes by cardinality.
    abs_few = _find_term(idx, ["log10_sup:C(card_class)[T.few]", "C(card_class)[T.few]:log10_sup"])
    abs_many = _find_term(idx, ["log10_sup:C(card_class)[T.many]", "C(card_class)[T.many]:log10_sup"])

    abs_rows = [
        _contrast(fit, [("log10_sup", 1.0)], "abs_slope_single", label),
        _contrast(fit, [("log10_sup", 1.0)] + ([(abs_few, 1.0)] if abs_few else []), "abs_slope_few", label),
        _contrast(fit, [("log10_sup", 1.0)] + ([(abs_many, 1.0)] if abs_many else []), "abs_slope_many", label),
    ]

    # Relative-within-family slopes by cardinality (if present in model).
    rel_base = _find_term(idx, ["log10_sup_wf_z"])
    rel_few = _find_term(
        idx,
        [
            "log10_sup_wf_z:C(card_class)[T.few]",
            "C(card_class)[T.few]:log10_sup_wf_z",
        ],
    )
    rel_many = _find_term(
        idx,
        [
            "log10_sup_wf_z:C(card_class)[T.many]",
            "C(card_class)[T.many]:log10_sup_wf_z",
        ],
    )
    rel_rows = [
        _contrast(
            fit,
            ([(rel_base, 1.0)] if rel_base else []),
            "rel_slope_single",
            label,
        ),
        _contrast(
            fit,
            ([(rel_base, 1.0)] if rel_base else []) + ([(rel_few, 1.0)] if rel_few else []),
            "rel_slope_few",
            label,
        ),
        _contrast(
            fit,
            ([(rel_base, 1.0)] if rel_base else []) + ([(rel_many, 1.0)] if rel_many else []),
            "rel_slope_many",
            label,
        ),
    ]

    # Direction effects by cardinality.
    dmain = _find_term(idx, ["C(direction)[T.SsO]"])
    dfew = _find_term(
        idx,
        [
            "C(direction)[T.SsO]:C(card_class)[T.few]",
            "C(card_class)[T.few]:C(direction)[T.SsO]",
        ],
    )
    dmany = _find_term(
        idx,
        [
            "C(direction)[T.SsO]:C(card_class)[T.many]",
            "C(card_class)[T.many]:C(direction)[T.SsO]",
        ],
    )
    dir_rows = [
        _contrast(fit, ([(dmain, 1.0)] if dmain else []), "direction_SsO_vs_SOs_single", label),
        _contrast(
            fit,
            ([(dmain, 1.0)] if dmain else []) + ([(dfew, 1.0)] if dfew else []),
            "direction_SsO_vs_SOs_few",
            label,
        ),
        _contrast(
            fit,
            ([(dmain, 1.0)] if dmain else []) + ([(dmany, 1.0)] if dmany else []),
            "direction_SsO_vs_SOs_many",
            label,
        ),
    ]

    pd.DataFrame(abs_rows + rel_rows).to_csv(out_dir / f"table_exposure_slopes_{tag}.csv", index=False)
    pd.DataFrame(dir_rows).to_csv(out_dir / f"table_direction_contrasts_{tag}.csv", index=False)


def standardized_p10_p90_contrasts(fit, df: pd.DataFrame, label: str, out_path: Path) -> None:
    # Quantiles computed on unique pattern clusters in each subgroup to avoid duplicate replication.
    uniq = df[["cluster_id", "card_class", "direction", "sup"]].drop_duplicates().copy()

    rows = []
    for card in CARD_LEVELS:
        for direc in DIRECTION_LEVELS:
            sub = uniq[(uniq["card_class"] == card) & (uniq["direction"] == direc)]
            if len(sub) < 2:
                continue
            sup_p10 = float(sub["sup"].quantile(0.10))
            sup_p90 = float(sub["sup"].quantile(0.90))
            if not np.isfinite(sup_p10) or not np.isfinite(sup_p90) or sup_p10 <= 0 or sup_p90 <= 0:
                continue
            l10, l90 = math.log10(sup_p10), math.log10(sup_p90)

            new_low = df.copy()
            new_low["card_class"] = pd.Categorical([card] * len(new_low), categories=CARD_LEVELS, ordered=True)
            new_low["direction"] = pd.Categorical([direc] * len(new_low), categories=DIRECTION_LEVELS, ordered=True)
            new_low["log10_sup"] = l10

            new_high = df.copy()
            new_high["card_class"] = pd.Categorical([card] * len(new_high), categories=CARD_LEVELS, ordered=True)
            new_high["direction"] = pd.Categorical([direc] * len(new_high), categories=DIRECTION_LEVELS, ordered=True)
            new_high["log10_sup"] = l90

            p_low = fit.predict(new_low)
            p_high = fit.predict(new_high)
            w = df["n"].astype(float)
            acc_low = 100.0 * float(np.average(p_low, weights=w))
            acc_high = 100.0 * float(np.average(p_high, weights=w))

            rows.append(
                {
                    "label": label,
                    "card_class": card,
                    "direction": direc,
                    "n_clusters": int(len(sub)),
                    "sup_p10": sup_p10,
                    "sup_p90": sup_p90,
                    "acc_pred_at_p10_pct": acc_low,
                    "acc_pred_at_p90_pct": acc_high,
                    "delta_p90_minus_p10_pp": acc_high - acc_low,
                }
            )

    out = pd.DataFrame(rows).sort_values(["card_class", "direction"]).reset_index(drop=True)
    out.to_csv(out_path, index=False)


def run_suite(df: pd.DataFrame, label: str, out_dir: Path, model_control: str, include_prompt: bool) -> None:
    f_base = build_formula(model_control, include_prompt=include_prompt, include_abs=False, include_rel=False)
    f_abs = build_formula(model_control, include_prompt=include_prompt, include_abs=True, include_rel=False)
    f_abs_rel = build_formula(model_control, include_prompt=include_prompt, include_abs=True, include_rel=True)

    # For model comparisons (LRT), use non-robust likelihood fits.
    m_base = fit_glm(df, f_base, cluster_robust=False)
    m_abs = fit_glm(df, f_abs, cluster_robust=False)
    m_abs_rel = fit_glm(df, f_abs_rel, cluster_robust=False)

    comp_rows = [
        extract_model_row(m_base, label, "M0_base_no_exposure"),
        extract_model_row(m_abs, label, "M1_plus_absolute_exposure"),
        extract_model_row(m_abs_rel, label, "M2_plus_relative_within_family"),
    ]

    lr1, ddf1, p1 = lrt_row(m_base, m_abs)
    lr2, ddf2, p2 = lrt_row(m_abs, m_abs_rel)
    comp_rows[0].update({"delta_deviance_vs_prev": np.nan, "delta_df_vs_prev": np.nan, "p_lrt_vs_prev": np.nan})
    comp_rows[1].update({"delta_deviance_vs_prev": lr1, "delta_df_vs_prev": ddf1, "p_lrt_vs_prev": p1})
    comp_rows[2].update({"delta_deviance_vs_prev": lr2, "delta_df_vs_prev": ddf2, "p_lrt_vs_prev": p2})

    pd.DataFrame(comp_rows).to_csv(out_dir / f"table_model_comparison_{label}.csv", index=False)

    # For contrasts/inference, use cluster-robust fit on richer models.
    m_abs_rob = fit_glm(df, f_abs, cluster_robust=True)
    m_abs_rel_rob = fit_glm(df, f_abs_rel, cluster_robust=True)

    coeff_abs = pd.DataFrame(
        {
            "term": m_abs_rob.params.index,
            "coef_logit": m_abs_rob.params.values,
            "se_cluster": m_abs_rob.bse.values,
            "z": m_abs_rob.tvalues.values,
            "p": m_abs_rob.pvalues.values,
        }
    )
    coeff_abs["label"] = label
    coeff_abs.to_csv(out_dir / f"coefficients_abs_{label}.csv", index=False)

    coeff_abs_rel = pd.DataFrame(
        {
            "term": m_abs_rel_rob.params.index,
            "coef_logit": m_abs_rel_rob.params.values,
            "se_cluster": m_abs_rel_rob.bse.values,
            "z": m_abs_rel_rob.tvalues.values,
            "p": m_abs_rel_rob.pvalues.values,
        }
    )
    coeff_abs_rel["label"] = label
    coeff_abs_rel.to_csv(out_dir / f"coefficients_abs_rel_{label}.csv", index=False)

    exposure_and_direction_contrasts(m_abs_rob, label, out_dir, tag=f"abs_{label}")
    exposure_and_direction_contrasts(m_abs_rel_rob, label, out_dir, tag=f"abs_rel_{label}")
    standardized_p10_p90_contrasts(
        m_abs_rob,
        df,
        label=label,
        out_path=out_dir / f"table_p10_p90_contrasts_{label}.csv",
    )


def combine_for_paper(out_dir: Path) -> None:
    labels = ["overall", "prompt_few", "prompt_zero"]

    # Combined nested comparison.
    cmp_frames = []
    for lb in labels:
        p = out_dir / f"table_model_comparison_{lb}.csv"
        if p.exists():
            cmp_frames.append(pd.read_csv(p))
    if cmp_frames:
        pd.concat(cmp_frames, ignore_index=True).to_csv(out_dir / "table_model_comparison_all.csv", index=False)

    # Combined P10->P90 contrasts.
    p_frames = []
    for lb in labels:
        p = out_dir / f"table_p10_p90_contrasts_{lb}.csv"
        if p.exists():
            p_frames.append(pd.read_csv(p))
    if p_frames:
        pd.concat(p_frames, ignore_index=True).to_csv(out_dir / "table_p10_p90_contrasts_all.csv", index=False)

    # Combined exposure slopes (abs and abs+rel fits).
    e_frames = []
    for pref in ["abs", "abs_rel"]:
        for lb in labels:
            p = out_dir / f"table_exposure_slopes_{pref}_{lb}.csv"
            if p.exists():
                t = pd.read_csv(p)
                t["model_variant"] = pref
                e_frames.append(t)
    if e_frames:
        pd.concat(e_frames, ignore_index=True).to_csv(out_dir / "table_exposure_slopes_all.csv", index=False)

    # Combined direction contrasts.
    d_frames = []
    for pref in ["abs", "abs_rel"]:
        for lb in labels:
            p = out_dir / f"table_direction_contrasts_{pref}_{lb}.csv"
            if p.exists():
                t = pd.read_csv(p)
                t["model_variant"] = pref
                d_frames.append(t)
    if d_frames:
        pd.concat(d_frames, ignore_index=True).to_csv(out_dir / "table_direction_contrasts_all.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental exposure analyses for decomposition.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition_incremental",
    )
    parser.add_argument(
        "--model-control",
        type=str,
        default="name",
        choices=["name", "fam"],
        help="name: C(model_name); fam: C(model_family)+C(model_size)",
    )
    parser.add_argument(
        "--fit-per-prompt",
        action="store_true",
        help="Also run prompt-specific suites for few and zero.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = load_cells(args.cells_csv)
    cells.to_csv(args.out_dir / "cells_used.csv", index=False)
    print(f"[info] loaded cells={len(cells):,}, weighted_n={int(cells['n'].sum()):,}")

    print("[info] running overall suite...")
    run_suite(
        cells,
        label="overall",
        out_dir=args.out_dir,
        model_control=args.model_control,
        include_prompt=True,
    )

    if args.fit_per_prompt:
        for pm in PROMPT_LEVELS:
            g = cells[cells["prompt_mode"] == pm].copy()
            if g.empty:
                continue
            print(f"[info] running prompt suite: {pm}")
            run_suite(
                g,
                label=f"prompt_{pm}",
                out_dir=args.out_dir,
                model_control=args.model_control,
                include_prompt=False,
            )

    combine_for_paper(args.out_dir)
    print(f"[ok] outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
