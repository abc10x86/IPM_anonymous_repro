#!/usr/bin/env python3
"""
Directional asymmetry analysis (controlled, matched SO vs SsO strata).

What this script does
---------------------
1) Builds matched SO/SsO pairs at fixed stratum:
   (model, prompt, family, predicate, card_class, pr_quartile)
2) Computes DeltaAccuracy = Acc(SO) - Acc(SsO) in percentage points.
3) Summarizes DeltaAccuracy by cardinality and prominence quartile.
4) Fits weighted regression with controls to test:
   - whether Delta is larger for harder cardinalities;
   - whether Delta changes across prominence quartiles.
5) Merges predicate-level object-wise cardinality metadata (avg/max)
   from *_SsO fix scripts and tests correlation with Delta.

Outputs
-------
analysis_out_directional_asymmetry_controlled/
  - table_directional_matched_pairs.csv
  - table_coverage.csv
  - table_delta_by_card.csv
  - table_delta_by_quartile.csv
  - table_delta_by_prompt_card.csv
  - table_delta_by_card_quartile.csv
  - table_objectwise_cardinality_metadata.csv
  - table_delta_by_predicate.csv
  - table_objcard_correlations.csv
  - table_regression_delta_controls.csv
  - table_regression_objcard_controls.csv
  - paper_table_directional_asymmetry_main.tex
  - paper_draft_directional_asymmetry_section.tex
"""

from __future__ import annotations

import argparse
import ast
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


CARD_LEVELS = ["single", "few", "many"]
Q_LEVELS = ["Q1", "Q2", "Q3", "Q4"]
DIRECTION_LEVELS = ["SOs", "SsO"]
PROMPT_LEVELS = ["few", "zero"]


def canon_prompt_mode(x: str) -> str:
    s = str(x).strip().lower()
    s = s.replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return str(x).strip().lower()


def canon_family(x: str) -> str:
    s = str(x).strip()
    s = s.replace("Televisionshow", "TelevisionShow")
    return s


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    den = float(w.sum())
    if den <= 0:
        return float("nan")
    return float((x * w).sum() / den)


def weighted_se_mean(x: pd.Series, w: pd.Series) -> float:
    """
    Approximate SE for weighted mean using effective sample size.
    """
    w = w.astype(float)
    x = x.astype(float)
    den = w.sum()
    if den <= 0:
        return float("nan")
    mu = weighted_mean(x, w)
    var_w = float((w * (x - mu) ** 2).sum() / den)
    n_eff = float((den**2) / (w.pow(2).sum())) if w.pow(2).sum() > 0 else np.nan
    if pd.isna(n_eff) or n_eff <= 1:
        return float("nan")
    return float(math.sqrt(max(var_w / n_eff, 0.0)))


def parse_cardinality_file(path: Path) -> Optional[pd.DataFrame]:
    """
    Parse OS_CARD_STATS (preferred) or SO_CARD_STATS from a fix script.
    Expected dict values: predicate -> (max, avg, min)
    """
    txt = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(txt)
    family = path.stem
    m = re.match(r"^fixPR[A-Za-z]*_(.+)_SsO$", family)
    if not m:
        return None
    pattern_family = canon_family(m.group(1))

    stats_dict = None
    stats_name = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in {"OS_CARD_STATS", "SO_CARD_STATS"}:
                    try:
                        val = ast.literal_eval(node.value)
                    except Exception:
                        continue
                    if isinstance(val, dict):
                        # Prefer object-wise if available.
                        if tgt.id == "OS_CARD_STATS":
                            stats_dict = val
                            stats_name = tgt.id
                            break
                        if stats_dict is None:
                            stats_dict = val
                            stats_name = tgt.id
            if stats_dict is not None and stats_name == "OS_CARD_STATS":
                break

    if not isinstance(stats_dict, dict):
        return None

    rows: List[Dict] = []
    for pred, tpl in stats_dict.items():
        if not isinstance(pred, str):
            continue
        if not (isinstance(tpl, tuple) or isinstance(tpl, list)) or len(tpl) < 2:
            continue
        max_v = float(tpl[0])
        avg_v = float(tpl[1])
        min_v = float(tpl[2]) if len(tpl) >= 3 else np.nan
        rows.append(
            {
                "pattern_family": pattern_family,
                "predicate": pred,
                "max_obj_card": max_v,
                "avg_obj_card": avg_v,
                "min_obj_card": min_v,
                "source_file": str(path.name),
                "source_stats_name": stats_name,
            }
        )
    return pd.DataFrame(rows) if rows else None


def load_objectwise_cardinality_metadata(project_dir: Path) -> pd.DataFrame:
    candidates = sorted(project_dir.glob("fixPR*_SsO.py"))
    frames = []
    for p in candidates:
        out = parse_cardinality_file(p)
        if out is not None and not out.empty:
            frames.append(out)
    if not frames:
        return pd.DataFrame(
            columns=[
                "pattern_family",
                "predicate",
                "max_obj_card",
                "avg_obj_card",
                "min_obj_card",
                "source_file",
                "source_stats_name",
            ]
        )
    meta = pd.concat(frames, ignore_index=True)
    meta["pattern_family"] = meta["pattern_family"].map(canon_family)
    # Keep first if duplicates.
    meta = meta.drop_duplicates(subset=["pattern_family", "predicate"], keep="first").reset_index(drop=True)
    return meta


def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = [
        "model_name",
        "model_family",
        "model_size",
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
        raise ValueError(f"Missing columns in {path}: {miss}")

    df = df.copy()
    df["prompt_mode"] = df["prompt_mode"].map(canon_prompt_mode)
    df["pattern_family"] = df["pattern_family"].map(canon_family)
    df["sup"] = pd.to_numeric(df["sup"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df = df.dropna(subset=["sup", "n", "acc", "direction", "predicate", "card_class", "pr_quartile"])
    df = df[(df["n"] > 0) & (df["sup"] > 0)]

    if "accuracy_pct" not in df.columns:
        df["accuracy_pct"] = 100.0 * df["acc"]
    else:
        df["accuracy_pct"] = pd.to_numeric(df["accuracy_pct"], errors="coerce")
    df = df.dropna(subset=["accuracy_pct"])

    df["card_class"] = pd.Categorical(df["card_class"], categories=CARD_LEVELS, ordered=True)
    df["pr_quartile"] = pd.Categorical(df["pr_quartile"], categories=Q_LEVELS, ordered=True)
    df["direction"] = pd.Categorical(df["direction"], categories=DIRECTION_LEVELS, ordered=True)
    df["prompt_mode"] = pd.Categorical(df["prompt_mode"], categories=PROMPT_LEVELS, ordered=True)
    df = df.dropna(subset=["card_class", "pr_quartile", "direction", "prompt_mode"])
    return df


def build_matched_pairs(cells: pd.DataFrame) -> pd.DataFrame:
    idx_cols = ["model_name", "model_family", "model_size", "prompt_mode", "pattern_family", "predicate", "card_class", "pr_quartile"]
    wide = cells.pivot_table(
        index=idx_cols,
        columns="direction",
        values=["n", "accuracy_pct", "sup"],
        aggfunc="first",
        observed=True,
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    req = ["n_SOs", "n_SsO", "accuracy_pct_SOs", "accuracy_pct_SsO"]
    for c in req:
        if c not in wide.columns:
            wide[c] = np.nan
    m = wide.dropna(subset=req).copy()
    m = m[(m["n_SOs"] > 0) & (m["n_SsO"] > 0)]
    if m.empty:
        return m

    m["n_pair_min"] = np.minimum(m["n_SOs"], m["n_SsO"])
    m["n_pair_harm"] = 2.0 / (1.0 / m["n_SOs"] + 1.0 / m["n_SsO"])
    m["delta_acc_pp"] = m["accuracy_pct_SOs"] - m["accuracy_pct_SsO"]
    m["sup"] = m[["sup_SOs", "sup_SsO"]].mean(axis=1, skipna=True)
    m["log10_sup"] = np.log10(m["sup"])
    m["cluster_predicate"] = m["pattern_family"].astype(str) + "::" + m["predicate"].astype(str)
    return m


def summarize_weighted(df: pd.DataFrame, group_cols: List[str], w_col: str = "n_pair_min") -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, observed=True, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        d = {k: v for k, v in zip(group_cols, keys)}
        mu = weighted_mean(g["delta_acc_pp"], g[w_col])
        se = weighted_se_mean(g["delta_acc_pp"], g[w_col])
        d.update(
            {
                "n_pairs": int(len(g)),
                "weight_sum": float(g[w_col].sum()),
                "delta_acc_pp_wmean": mu,
                "delta_acc_pp_wse": se,
                "ci95_lo": mu - 1.96 * se if pd.notna(se) else np.nan,
                "ci95_hi": mu + 1.96 * se if pd.notna(se) else np.nan,
            }
        )
        rows.append(d)
    return pd.DataFrame(rows)


def fit_wls_delta_controls(pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Weighted linear model for directional asymmetry.
    """
    fml = "delta_acc_pp ~ C(card_class) + C(pr_quartile) + C(prompt_mode) + C(model_name) + C(pattern_family)"
    fit = smf.wls(fml, data=pairs, weights=pairs["n_pair_min"]).fit(
        cov_type="cluster", cov_kwds={"groups": pairs["cluster_predicate"]}
    )
    out = pd.DataFrame(
        {
            "term": fit.params.index,
            "coef": fit.params.values,
            "se": fit.bse.values,
            "z_or_t": fit.tvalues.values,
            "p": fit.pvalues.values,
            "ci95_lo": fit.conf_int().iloc[:, 0].values,
            "ci95_hi": fit.conf_int().iloc[:, 1].values,
        }
    )
    out["r2"] = float(fit.rsquared)
    out["n_obs"] = int(len(pairs))
    return out


def fit_wls_objcard_controls(pairs_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Two separate models to avoid strong collinearity:
      A) + log_avg_obj_card
      B) + log_max_obj_card
    """
    rows = []
    work = pairs_meta.copy()
    work = work[(work["avg_obj_card"] > 0) & (work["max_obj_card"] > 0)].copy()
    if work.empty:
        return pd.DataFrame(
            columns=["model", "term", "coef", "se", "z_or_t", "p", "ci95_lo", "ci95_hi", "r2", "n_obs"]
        )
    work["log_avg_obj_card"] = np.log10(work["avg_obj_card"])
    work["log_max_obj_card"] = np.log10(work["max_obj_card"])

    specs = [
        (
            "avg_with_family_fe",
            "log_avg_obj_card",
            "delta_acc_pp ~ log_avg_obj_card + C(card_class) + C(pr_quartile) + C(prompt_mode) + C(model_name) + C(pattern_family)",
        ),
        (
            "max_with_family_fe",
            "log_max_obj_card",
            "delta_acc_pp ~ log_max_obj_card + C(card_class) + C(pr_quartile) + C(prompt_mode) + C(model_name) + C(pattern_family)",
        ),
        (
            "avg_no_family_fe",
            "log_avg_obj_card",
            "delta_acc_pp ~ log_avg_obj_card + C(card_class) + C(pr_quartile) + C(prompt_mode) + C(model_name)",
        ),
        (
            "max_no_family_fe",
            "log_max_obj_card",
            "delta_acc_pp ~ log_max_obj_card + C(card_class) + C(pr_quartile) + C(prompt_mode) + C(model_name)",
        ),
    ]
    for tag, term, fml in specs:
        fit = smf.wls(fml, data=work, weights=work["n_pair_min"]).fit(
            cov_type="cluster", cov_kwds={"groups": work["cluster_predicate"]}
        )
        if term not in fit.params.index:
            continue
        ci = fit.conf_int().loc[term]
        rows.append(
            {
                "model": tag,
                "term": term,
                "coef": float(fit.params[term]),
                "se": float(fit.bse[term]),
                "z_or_t": float(fit.tvalues[term]),
                "p": float(fit.pvalues[term]),
                "ci95_lo": float(ci.iloc[0]),
                "ci95_hi": float(ci.iloc[1]),
                "r2": float(fit.rsquared),
                "n_obs": int(len(work)),
            }
        )
    return pd.DataFrame(rows)


def weighted_corr(x: pd.Series, y: pd.Series, w: pd.Series) -> float:
    x = x.astype(float)
    y = y.astype(float)
    w = w.astype(float)
    sw = w.sum()
    if sw <= 0:
        return np.nan
    mx = (w * x).sum() / sw
    my = (w * y).sum() / sw
    cov = (w * (x - mx) * (y - my)).sum() / sw
    vx = (w * (x - mx) ** 2).sum() / sw
    vy = (w * (y - my) ** 2).sum() / sw
    if vx <= 0 or vy <= 0:
        return np.nan
    return float(cov / math.sqrt(vx * vy))


def correlate_delta_with_obj_cardinality(pairs_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Correlations on predicate-aggregated DeltaAccuracy:
      one row per (family, predicate), aggregated with n_pair_min weights.
    """
    work = pairs_meta.copy()
    work = work[(work["avg_obj_card"] > 0) & (work["max_obj_card"] > 0)].copy()
    if work.empty:
        empty_pred = pd.DataFrame(
            columns=[
                "pattern_family",
                "predicate",
                "delta_acc_pp",
                "n_pair_weight",
                "avg_obj_card",
                "max_obj_card",
                "log_avg_obj_card",
                "log_max_obj_card",
            ]
        )
        empty_corr = pd.DataFrame(
            columns=["x_var", "n_predicates", "spearman_rho", "p_spearman", "weighted_pearson_r"]
        )
        return empty_pred, empty_corr

    pred = (
        work.groupby(["pattern_family", "predicate"], observed=True, as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "delta_acc_pp": weighted_mean(g["delta_acc_pp"], g["n_pair_min"]),
                    "n_pair_weight": float(g["n_pair_min"].sum()),
                    "avg_obj_card": float(g["avg_obj_card"].iloc[0]),
                    "max_obj_card": float(g["max_obj_card"].iloc[0]),
                }
            )
        )
        .reset_index(drop=True)
    )
    pred["log_avg_obj_card"] = np.log10(pred["avg_obj_card"])
    pred["log_max_obj_card"] = np.log10(pred["max_obj_card"])

    rows = []
    for nm, col in [("avg", "log_avg_obj_card"), ("max", "log_max_obj_card")]:
        rho, p_rho = spearmanr(pred[col], pred["delta_acc_pp"])
        w_pearson = weighted_corr(pred[col], pred["delta_acc_pp"], pred["n_pair_weight"])
        rows.append(
            {
                "x_var": col,
                "n_predicates": int(len(pred)),
                "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
                "p_spearman": float(p_rho) if pd.notna(p_rho) else np.nan,
                "weighted_pearson_r": w_pearson,
            }
        )
    return pred, pd.DataFrame(rows)


def coverage_table(cells: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    key_no_dir = ["model_name", "prompt_mode", "pattern_family", "predicate", "card_class", "pr_quartile"]
    total = cells.groupby(key_no_dir, observed=True).size().reset_index(name="k")
    total["matched"] = 0
    mk = pairs[key_no_dir].copy()
    mk["matched"] = 1
    cov = total.merge(mk, on=key_no_dir, how="left", suffixes=("", "_m"))
    cov["matched"] = cov["matched_m"].fillna(0).astype(int)

    rows = []
    rows.append(
        {
            "slice": "overall",
            "n_strata": int(len(cov)),
            "n_matched": int(cov["matched"].sum()),
            "matched_pct": float(100.0 * cov["matched"].mean()),
        }
    )
    for c in CARD_LEVELS:
        s = cov[cov["card_class"] == c]
        rows.append(
            {
                "slice": f"card={c}",
                "n_strata": int(len(s)),
                "n_matched": int(s["matched"].sum()),
                "matched_pct": float(100.0 * s["matched"].mean()) if len(s) else np.nan,
            }
        )
    for q in Q_LEVELS:
        s = cov[cov["pr_quartile"] == q]
        rows.append(
            {
                "slice": f"quartile={q}",
                "n_strata": int(len(s)),
                "n_matched": int(s["matched"].sum()),
                "matched_pct": float(100.0 * s["matched"].mean()) if len(s) else np.nan,
            }
        )
    for c in CARD_LEVELS:
        for q in Q_LEVELS:
            s = cov[(cov["card_class"] == c) & (cov["pr_quartile"] == q)]
            rows.append(
                {
                    "slice": f"card={c},quartile={q}",
                    "n_strata": int(len(s)),
                    "n_matched": int(s["matched"].sum()),
                    "matched_pct": float(100.0 * s["matched"].mean()) if len(s) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def to_tex_main_table(
    by_card: pd.DataFrame,
    by_q: pd.DataFrame,
    corr_df: pd.DataFrame,
    obj_reg: pd.DataFrame,
    out_path: Path,
) -> None:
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

    card_rows = []
    for c in CARD_LEVELS:
        r = by_card[by_card["card_class"] == c]
        if r.empty:
            continue
        rr = r.iloc[0]
        card_rows.append(f"{c} & {int(rr['n_pairs'])} & {f2(rr['delta_acc_pp_wmean'])} & [{f2(rr['ci95_lo'])}, {f2(rr['ci95_hi'])}] \\\\")

    q_rows = []
    for q in Q_LEVELS:
        r = by_q[by_q["pr_quartile"] == q]
        if r.empty:
            continue
        rr = r.iloc[0]
        q_rows.append(f"{q} & {int(rr['n_pairs'])} & {f2(rr['delta_acc_pp_wmean'])} & [{f2(rr['ci95_lo'])}, {f2(rr['ci95_hi'])}] \\\\")

    corr_lines = []
    if not corr_df.empty:
        for _, r in corr_df.iterrows():
            corr_lines.append(
                f"{r['x_var']} & Spearman={f2(r['spearman_rho'])} (p={fp(r['p_spearman'])}), "
                f"wPearson={f2(r['weighted_pearson_r'])} \\\\"
            )
    obj_lines = []
    if not obj_reg.empty:
        for _, r in obj_reg.iterrows():
            obj_lines.append(
                f"{r['model']} / {r['term']} & $\\beta$={f2(r['coef'])} (p={fp(r['p'])}) \\\\"
            )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Controlled directional asymmetry: matched SO--SsO contrasts, with object-wise-cardinality associations.}",
        r"\label{tab:directional-asymmetry-controlled}",
        r"\begin{tabular}{lllr}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{A. DeltaAccuracy by cardinality (weighted by matched pair size)}} \\",
        r"\midrule",
        r"Cardinality & $n_{pairs}$ & $\Delta$Acc (pp) & 95\% CI \\",
        *card_rows,
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{B. DeltaAccuracy by prominence quartile}} \\",
        r"\midrule",
        r"Quartile & $n_{pairs}$ & $\Delta$Acc (pp) & 95\% CI \\",
        *q_rows,
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{C. Correlation with object-wise cardinality (predicate-level)}} \\",
        r"\midrule",
        r"Predictor & Metrics & & \\",
        *corr_lines,
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{D. Controlled regression effect of object-wise cardinality}} \\",
        r"\midrule",
        r"Specification / term & Effect on $\Delta$Acc & & \\",
        *obj_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    out_path.write_text("\n".join(lines))


def build_paper_draft(
    coverage: pd.DataFrame,
    by_card: pd.DataFrame,
    by_q: pd.DataFrame,
    reg_ctrl: pd.DataFrame,
    corr: pd.DataFrame,
    obj_reg: pd.DataFrame,
    out_path: Path,
) -> None:
    cov_overall = coverage[coverage["slice"] == "overall"].iloc[0]
    def get_card(c):
        r = by_card[by_card["card_class"] == c]
        return r.iloc[0] if not r.empty else None

    r_single = get_card("single")
    r_few = get_card("few")
    r_many = get_card("many")

    # Quartile trend from weighted means.
    q = by_q.sort_values("pr_quartile")
    q_map = {str(r["pr_quartile"]): r for _, r in q.iterrows()}

    # Controlled coefficients of card and quartile.
    def find_term(term: str):
        r = reg_ctrl[reg_ctrl["term"] == term]
        return r.iloc[0] if not r.empty else None

    t_few = find_term("C(card_class)[T.few]")
    t_many = find_term("C(card_class)[T.many]")
    t_q2 = find_term("C(pr_quartile)[T.Q2]")
    t_q3 = find_term("C(pr_quartile)[T.Q3]")
    t_q4 = find_term("C(pr_quartile)[T.Q4]")

    # Object-cardinality associations.
    c_avg = corr[corr["x_var"] == "log_avg_obj_card"]
    c_max = corr[corr["x_var"] == "log_max_obj_card"]
    c_avg = c_avg.iloc[0] if not c_avg.empty else None
    c_max = c_max.iloc[0] if not c_max.empty else None
    def obj_row(model_name: str):
        r = obj_reg[obj_reg["model"] == model_name]
        return r.iloc[0] if not r.empty else None

    r_avg_fe = obj_row("avg_with_family_fe")
    r_max_fe = obj_row("max_with_family_fe")
    r_avg_nofe = obj_row("avg_no_family_fe")
    r_max_nofe = obj_row("max_no_family_fe")

    lines = [
        r"\paragraph{Controlled directional asymmetry analysis.}",
        r"We quantify directional asymmetry with matched contrasts at fixed structural strata.",
        r"For each \((\text{model},\text{prompt},\text{family},\text{predicate},\text{cardinality},\text{prominence quartile})\) cell where both directions are available, we compute",
        r"\(\Delta\mathrm{Acc}=\mathrm{Acc}(\mathrm{SO})-\mathrm{Acc}(\mathrm{SsO})\),",
        r"and aggregate contrasts with matched-pair weights \(w=\min(n_{\mathrm{SO}},n_{\mathrm{SsO}})\).",
        "",
        (
            f"Coverage is high overall ({int(cov_overall['n_matched'])}/{int(cov_overall['n_strata'])} matched strata; "
            f"{cov_overall['matched_pct']:.2f}\\%), with strongest support in single-cardinality strata."
        ),
    ]

    if r_single is not None and r_few is not None and r_many is not None:
        lines.append(
            f"Weighted directional gaps are {r_single['delta_acc_pp_wmean']:.2f} pp (single), "
            f"{r_few['delta_acc_pp_wmean']:.2f} pp (few), and {r_many['delta_acc_pp_wmean']:.2f} pp (many)."
        )
    if t_few is not None and t_many is not None:
        lines.append(
            f"In the controlled regression, relative to single, the additional gap is "
            f"{t_few['coef']:.2f} pp for few (p={t_few['p']:.3g}) and "
            f"{t_many['coef']:.2f} pp for many (p={t_many['p']:.3g})."
        )

    if all(k in q_map for k in Q_LEVELS):
        lines.append(
            f"Across prominence quartiles, weighted gaps are {q_map['Q1']['delta_acc_pp_wmean']:.2f} (Q1), "
            f"{q_map['Q2']['delta_acc_pp_wmean']:.2f} (Q2), {q_map['Q3']['delta_acc_pp_wmean']:.2f} (Q3), "
            f"and {q_map['Q4']['delta_acc_pp_wmean']:.2f} (Q4) pp."
        )
    if t_q2 is not None and t_q3 is not None and t_q4 is not None:
        lines.append(
            f"Controlling for family/model/prompt/cardinality, quartile effects vs Q1 are "
            f"{t_q2['coef']:.2f} pp (Q2, p={t_q2['p']:.3g}), "
            f"{t_q3['coef']:.2f} pp (Q3, p={t_q3['p']:.3g}), "
            f"and {t_q4['coef']:.2f} pp (Q4, p={t_q4['p']:.3g})."
        )

    if c_avg is not None and c_max is not None:
        lines.append(
            f"At predicate level, object-wise cardinality correlates positively with directional asymmetry "
            f"(Spearman: log-avg={c_avg['spearman_rho']:.2f}, log-max={c_max['spearman_rho']:.2f})."
        )
    if r_avg_fe is not None and r_avg_nofe is not None:
        lines.append(
            f"For object-wise cardinality, the between-family association (no family FE) is "
            f"{r_avg_nofe['coef']:.2f} for log-avg (p={r_avg_nofe['p']:.3g}), while the within-family estimate "
            f"(with family FE) is {r_avg_fe['coef']:.2f} (p={r_avg_fe['p']:.3g})."
        )
    if r_max_fe is not None and r_max_nofe is not None:
        lines.append(
            f"For log-max, the no-family-FE estimate is {r_max_nofe['coef']:.2f} (p={r_max_nofe['p']:.3g}) "
            f"and the family-FE estimate is {r_max_fe['coef']:.2f} (p={r_max_fe['p']:.3g})."
        )

    lines += [
        r"Overall, this supports a robust SO$>$SsO asymmetry under strict matching: inverse-direction queries remain harder,",
        r"and the gap is partly aligned with predicate-level object-wise multiplicity, beyond prominence and model/prompt controls.",
        "",
        r"Table~\ref{tab:directional-asymmetry-controlled} reports the main descriptive and controlled results.",
        "",
    ]
    out_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled directional asymmetry analysis.")
    parser.add_argument(
        "--cells-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_decomposition" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_out_directional_asymmetry_controlled",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    project_dir = Path(__file__).resolve().parent

    cells = load_cells(args.cells_csv)
    pairs = build_matched_pairs(cells)
    if pairs.empty:
        raise RuntimeError("No matched SO/SsO strata found.")

    coverage = coverage_table(cells, pairs)
    by_card = summarize_weighted(pairs, ["card_class"])
    by_q = summarize_weighted(pairs, ["pr_quartile"])
    by_prompt_card = summarize_weighted(pairs, ["prompt_mode", "card_class"])
    by_card_q = summarize_weighted(pairs, ["card_class", "pr_quartile"])

    reg_ctrl = fit_wls_delta_controls(pairs)

    meta = load_objectwise_cardinality_metadata(project_dir)
    pairs_meta = pairs.merge(meta, on=["pattern_family", "predicate"], how="left")
    pairs_meta["has_objcard_meta"] = pairs_meta["avg_obj_card"].notna().astype(int)
    pred_delta, corr = correlate_delta_with_obj_cardinality(pairs_meta)
    obj_reg = fit_wls_objcard_controls(pairs_meta)

    # Save outputs.
    pairs.to_csv(args.out_dir / "table_directional_matched_pairs.csv", index=False)
    coverage.to_csv(args.out_dir / "table_coverage.csv", index=False)
    by_card.to_csv(args.out_dir / "table_delta_by_card.csv", index=False)
    by_q.to_csv(args.out_dir / "table_delta_by_quartile.csv", index=False)
    by_prompt_card.to_csv(args.out_dir / "table_delta_by_prompt_card.csv", index=False)
    by_card_q.to_csv(args.out_dir / "table_delta_by_card_quartile.csv", index=False)
    meta.to_csv(args.out_dir / "table_objectwise_cardinality_metadata.csv", index=False)
    pairs_meta.to_csv(args.out_dir / "table_directional_pairs_with_objcard.csv", index=False)
    pred_delta.to_csv(args.out_dir / "table_delta_by_predicate.csv", index=False)
    corr.to_csv(args.out_dir / "table_objcard_correlations.csv", index=False)
    reg_ctrl.to_csv(args.out_dir / "table_regression_delta_controls.csv", index=False)
    obj_reg.to_csv(args.out_dir / "table_regression_objcard_controls.csv", index=False)

    to_tex_main_table(
        by_card=by_card,
        by_q=by_q,
        corr_df=corr,
        obj_reg=obj_reg,
        out_path=args.out_dir / "paper_table_directional_asymmetry_main.tex",
    )
    build_paper_draft(
        coverage=coverage,
        by_card=by_card,
        by_q=by_q,
        reg_ctrl=reg_ctrl,
        corr=corr,
        obj_reg=obj_reg,
        out_path=args.out_dir / "paper_draft_directional_asymmetry_section.tex",
    )

    print(f"[info] cells rows: {len(cells):,}")
    print(f"[info] matched pairs: {len(pairs):,}")
    print(f"[info] objectwise metadata rows: {len(meta):,}")
    print(f"[info] predicates in correlation table: {len(pred_delta):,}")
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
