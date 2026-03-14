#!/usr/bin/env python3
"""
Hallucination style by structure analysis.

Purpose
-------
Characterize error mode (unsure vs confident wrong/hallucination), not only error rate.

For each QA instance:
  - unsure (model abstains / verdict unsure)
  - correct
  - hallucination (non-unsure, non-correct)

Key metric:
  RiskProfile = Hallucination / (Hallucination + Unsure)

Outputs
-------
analysis_out_hallucination_style/
  table_strata_counts.csv
  table_sup_card_descriptive.csv
  table_sup_card_low_high_contrast.csv
  table_sup_card_quartile_descriptive.csv
  table_sup_card_prompt_descriptive.csv
  table_overall_summary.csv
  table_controlled_predicted_rates_sup_card.csv
  table_controlled_model_coefficients.csv
  paper_table_hallucination_style_main.tex
  paper_draft_hallucination_style_section.tex
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation_label_utils import classify_outcomes as classify_outcomes_with_mode


ROOT_DEFAULT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
OUT_DEFAULT = REPO_ROOT / "outputs" / "analysis_out_hallucination_style"

PR_ORDER = ["Q1", "Q2", "Q3", "Q4"]
CARD_ORDER = ["single", "few", "many"]
PROMPT_ORDER = ["few", "zero"]
SUP_BINS = ["S1", "S2", "S3", "S4"]


def canon_prompt_mode(x: str) -> str:
    s = str(x).strip().lower()
    s = s.replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return str(x).strip().lower()


def canon_family(x: str) -> str:
    return str(x).strip().replace("Televisionshow", "TelevisionShow")


def parse_family_direction(folder_name: str) -> Tuple[str, str]:
    m = re.match(r"^(.+?)_(SOs|SsO)$", folder_name)
    if m:
        return canon_family(m.group(1)), m.group(2)
    return canon_family(folder_name), "NA"


def _lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _is_unsure_token(s: pd.Series) -> pd.Series:
    return _lower(s).str.match(r"^_?unsure$")


def _looks_like_model_results(df: pd.DataFrame) -> bool:
    if "model_answer" not in df.columns:
        return False
    if not any(c.startswith("verdict_") for c in df.columns):
        return False
    needed = {"model_name", "prompt_mode", "pr_quartile", "card_class", "question", "predicate", "sup"}
    return len(needed.intersection(df.columns)) >= 6


def load_all_results(root_dir: Path) -> pd.DataFrame:
    if not root_dir.exists():
        raise FileNotFoundError(f"Root dir not found: {root_dir}")

    usecols = {
        "model_name",
        "model_family",
        "model_size",
        "prompt_mode",
        "predicate",
        "sup",
        "card_class",
        "pr_quartile",
        "question",
        "model_answer",
        "verdict_exact_match",
        "verdict_rouge_l",
        "verdict_bert_cosine",
        "verdict_primary",
    }

    frames: List[pd.DataFrame] = []
    csv_files = sorted(root_dir.rglob("*.csv"))
    for path in csv_files:
        try:
            df = pd.read_csv(path, usecols=lambda c: c in usecols)
        except Exception:
            continue
        if not _looks_like_model_results(df):
            continue

        family, direction = parse_family_direction(path.parent.name)
        df["pattern_family"] = family
        df["direction"] = direction
        frames.append(df)

    if not frames:
        raise RuntimeError(f"No valid result CSVs found under {root_dir}")
    out = pd.concat(frames, ignore_index=True)

    out["prompt_mode"] = out["prompt_mode"].map(canon_prompt_mode)
    out["pattern_family"] = out["pattern_family"].map(canon_family)
    out["sup"] = pd.to_numeric(out["sup"], errors="coerce")
    out = out.dropna(subset=["sup", "model_name", "prompt_mode", "pattern_family", "direction", "predicate", "card_class", "pr_quartile"])
    out = out[out["sup"] > 0].copy()
    return out


def add_support_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sup_bin"] = pd.cut(
        out["sup"],
        bins=[-np.inf, 291, 1240, 6955, np.inf],
        labels=SUP_BINS,
        right=True,
    )
    return out.dropna(subset=["sup_bin"]).copy()


def aggregate_outcomes(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    agg = (
        df.groupby(group_cols, observed=True, dropna=False)
        .agg(
            n_questions=("question", "size"),
            n_correct=("is_correct", "sum"),
            n_unsure=("is_unsure", "sum"),
            n_hallucination=("is_hallucination", "sum"),
        )
        .reset_index()
    )
    agg["acc_pct"] = 100.0 * agg["n_correct"] / agg["n_questions"]
    agg["unsure_pct"] = 100.0 * agg["n_unsure"] / agg["n_questions"]
    agg["halluc_pct"] = 100.0 * agg["n_hallucination"] / agg["n_questions"]
    agg["error_pool"] = agg["n_unsure"] + agg["n_hallucination"]
    agg["risk_profile_pct"] = np.where(
        agg["error_pool"] > 0,
        100.0 * agg["n_hallucination"] / agg["error_pool"],
        np.nan,
    )
    return agg


def low_high_contrast_sup_card(tbl_sup_card: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for card in CARD_ORDER:
        s = tbl_sup_card[tbl_sup_card["card_class"] == card]
        if s.empty:
            continue
        low = s[s["sup_bin"] == "S1"]
        high = s[s["sup_bin"] == "S4"]
        if low.empty or high.empty:
            continue
        l = low.iloc[0]
        h = high.iloc[0]
        rows.append(
            {
                "card_class": card,
                "n_low": int(l["n_questions"]),
                "unsure_low_pct": float(l["unsure_pct"]),
                "halluc_low_pct": float(l["halluc_pct"]),
                "risk_low_pct": float(l["risk_profile_pct"]),
                "n_high": int(h["n_questions"]),
                "unsure_high_pct": float(h["unsure_pct"]),
                "halluc_high_pct": float(h["halluc_pct"]),
                "risk_high_pct": float(h["risk_profile_pct"]),
                "delta_unsure_high_minus_low_pp": float(h["unsure_pct"] - l["unsure_pct"]),
                "delta_halluc_high_minus_low_pp": float(h["halluc_pct"] - l["halluc_pct"]),
                "delta_risk_high_minus_low_pp": float(h["risk_profile_pct"] - l["risk_profile_pct"]),
            }
        )
    return pd.DataFrame(rows)


def build_strata_for_model(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "model_name",
        "prompt_mode",
        "direction",
        "pattern_family",
        "predicate",
        "card_class",
        "pr_quartile",
        "sup_bin",
    ]
    strata = aggregate_outcomes(df, group_cols)
    strata["unsure_share"] = strata["n_unsure"] / strata["n_questions"]
    strata["halluc_share"] = strata["n_hallucination"] / strata["n_questions"]
    strata["risk_share"] = np.where(strata["error_pool"] > 0, strata["n_hallucination"] / strata["error_pool"], np.nan)
    return strata


def fit_binomial_share(
    data: pd.DataFrame,
    response_share: str,
    weight_col: str,
    formula_rhs: str,
) -> sm.GLM:
    fit_df = data.copy()
    fit_df = fit_df[np.isfinite(fit_df[response_share]) & np.isfinite(fit_df[weight_col]) & (fit_df[weight_col] > 0)].copy()
    formula = f"{response_share} ~ {formula_rhs}"
    mdl = smf.glm(
        formula=formula,
        data=fit_df,
        family=sm.families.Binomial(),
        freq_weights=fit_df[weight_col],
    )
    return mdl.fit(maxiter=200)


def standardized_pred_grid(
    fit,
    data: pd.DataFrame,
    weight_col: str,
    cards: Iterable[str],
    sup_bins: Iterable[str],
    label: str,
) -> pd.DataFrame:
    rows = []
    w = data[weight_col].astype(float)
    for card in cards:
        for sb in sup_bins:
            tmp = data.copy()
            tmp["card_class"] = card
            tmp["sup_bin"] = sb
            p = fit.predict(tmp)
            den = float(w.sum())
            pred_pct = float(100.0 * np.dot(p, w) / den) if den > 0 else np.nan
            rows.append(
                {
                    "metric": label,
                    "card_class": card,
                    "sup_bin": sb,
                    "pred_pct": pred_pct,
                }
            )
    return pd.DataFrame(rows)


def coef_table(fit, model_name: str) -> pd.DataFrame:
    ci = fit.conf_int()
    out = pd.DataFrame(
        {
            "model": model_name,
            "term": fit.params.index,
            "coef": fit.params.values,
            "se": fit.bse.values,
            "z_or_t": fit.tvalues.values,
            "p": fit.pvalues.values,
            "ci95_lo": ci.iloc[:, 0].values,
            "ci95_hi": ci.iloc[:, 1].values,
        }
    )
    return out


def to_tex_main(contrast: pd.DataFrame, pred_grid: pd.DataFrame, out_path: Path) -> None:
    def f2(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Hallucination style by structure: low-vs-high support contrasts and controlled predicted rates.}",
        r"\label{tab:hallucination-style-structure}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Card. & $n_{S1}$ & Unsure$_{S1}$ & Halluc$_{S1}$ & Risk$_{S1}$ & $n_{S4}$ & Unsure$_{S4}$ & Halluc$_{S4}$ & Risk$_{S4}$ \\",
        r"\midrule",
    ]
    for _, r in contrast.iterrows():
        lines.append(
            f"{r['card_class']} & {int(r['n_low'])} & {f2(r['unsure_low_pct'])} & {f2(r['halluc_low_pct'])} & {f2(r['risk_low_pct'])} & "
            f"{int(r['n_high'])} & {f2(r['unsure_high_pct'])} & {f2(r['halluc_high_pct'])} & {f2(r['risk_high_pct'])} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Controlled standardized predictions (averaged over observed covariates)}} \\",
        r"\midrule",
        r"Metric & Card. & S1 & S2 & S3 & S4 & & & \\",
    ]

    metric_labels = {
        "unsure_pct": "Unsure\\%",
        "halluc_pct": "Hallucination\\%",
        "risk_profile_pct": "RiskProfile\\%",
    }
    for metric in ["unsure_pct", "halluc_pct", "risk_profile_pct"]:
        g = pred_grid[pred_grid["metric"] == metric].copy()
        for card in CARD_ORDER:
            s = g[g["card_class"] == card]
            if s.empty:
                continue
            d = {row["sup_bin"]: row["pred_pct"] for _, row in s.iterrows()}
            lines.append(
                f"{metric_labels[metric]} & {card} & {f2(d.get('S1', np.nan))} & {f2(d.get('S2', np.nan))} & {f2(d.get('S3', np.nan))} & {f2(d.get('S4', np.nan))} & & & \\\\"
            )

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out_path.write_text("\n".join(lines))


def build_paper_draft(
    overall: pd.DataFrame,
    sup_card: pd.DataFrame,
    contrast: pd.DataFrame,
    pred_grid: pd.DataFrame,
    out_path: Path,
) -> None:
    ov = overall.iloc[0]

    def get_row(card):
        s = contrast[contrast["card_class"] == card]
        return s.iloc[0] if not s.empty else None

    rs = get_row("single")
    rf = get_row("few")
    rm = get_row("many")

    # Controlled predictions for concise reporting.
    def pred(metric, card, sb):
        s = pred_grid[(pred_grid["metric"] == metric) & (pred_grid["card_class"] == card) & (pred_grid["sup_bin"] == sb)]
        return float(s["pred_pct"].iloc[0]) if not s.empty else np.nan

    lines = [
        r"\paragraph{Hallucination style by structure.}",
        r"We extend the error analysis from overall accuracy to \emph{error mode}.",
        r"Each QA output is classified as \textit{correct}, \textit{unsure}, or \textit{hallucination} (confident wrong),",
        r"using the same precedence rule adopted in previous sections (unsure takes priority, then correctness by verdict agreement).",
        r"Besides absolute rates, we define a risk profile metric:",
        r"\[",
        r"\mathrm{RiskProfile} = 100\cdot \frac{N_{\mathrm{halluc}}}{N_{\mathrm{halluc}} + N_{\mathrm{unsure}}},",
        r"\]",
        r"which quantifies the share of \emph{confident wrong} errors among all non-correct outputs.",
        "",
        (
            f"The analysis covers {int(ov['n_questions_total']):,} QA instances (overall accuracy {ov['acc_pct_overall']:.2f}\\%, "
            f"unsure {ov['unsure_pct_overall']:.2f}\\%, hallucination {ov['halluc_pct_overall']:.2f}\\%)."
        ),
    ]

    if rs is not None and rf is not None and rm is not None:
        lines += [
            (
                f"Low-vs-high support contrasts (S1 vs S4) show a strong reduction of abstention for "
                f"\\textit{{single}} ({rs['unsure_low_pct']:.2f}\\%\\rightarrow{rs['unsure_high_pct']:.2f}\\%) "
                f"and \\textit{{few}} ({rf['unsure_low_pct']:.2f}\\%\\rightarrow{rf['unsure_high_pct']:.2f}\\%),"
                f" while hallucination changes more mildly in \\textit{{single}} ({rs['halluc_low_pct']:.2f}\\%\\rightarrow{rs['halluc_high_pct']:.2f}\\%)."
            ),
            (
                f"For \\textit{{many}}, uncertainty decreases ({rm['unsure_low_pct']:.2f}\\%\\rightarrow{rm['unsure_high_pct']:.2f}\\%), "
                f"but risk profile remains high ({rm['risk_low_pct']:.2f}\\%\\rightarrow{rm['risk_high_pct']:.2f}\\%),"
                f" indicating that residual errors are predominantly confident wrong."
            ),
        ]

    lines += [
        (
            f"Controlled standardized predictions (adjusting for model, prompt, direction, family, and prominence quartile) confirm the same pattern: "
            f"unsure rates decline with support in \\textit{{single}} and \\textit{{few}} "
            f"(e.g., single: {pred('unsure_pct','single','S1'):.2f}\\% at S1 vs {pred('unsure_pct','single','S4'):.2f}\\% at S4), "
            f"while risk profile stays markedly high for \\textit{{many}} "
            f"({pred('risk_profile_pct','many','S1'):.2f}\\% at S1; {pred('risk_profile_pct','many','S4'):.2f}\\% at S4)."
        ),
        r"Overall, structure predicts not only whether models fail, but \emph{how} they fail: lower-support settings induce more abstention,",
        r"whereas higher-cardinality settings concentrate error mass into confident wrong answers.",
        "",
        r"Table~\ref{tab:hallucination-style-structure} reports the main descriptive contrasts and controlled predictions.",
        "",
    ]

    out_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hallucination style by structure analysis.")
    parser.add_argument("--root-dir", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--label-mode", choices=["legacy", "primary"], default="primary")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_results(args.root_dir)
    qa = classify_outcomes_with_mode(raw, label_mode=args.label_mode)
    qa = add_support_bins(qa)

    qa["card_class"] = pd.Categorical(qa["card_class"], categories=CARD_ORDER, ordered=True)
    qa["pr_quartile"] = pd.Categorical(qa["pr_quartile"], categories=PR_ORDER, ordered=True)
    qa["prompt_mode"] = pd.Categorical(qa["prompt_mode"], categories=PROMPT_ORDER, ordered=True)
    qa["sup_bin"] = pd.Categorical(qa["sup_bin"], categories=SUP_BINS, ordered=True)

    # Descriptive tables.
    tbl_sup_card = aggregate_outcomes(qa, ["sup_bin", "card_class"]).sort_values(["card_class", "sup_bin"])
    tbl_sup_card_q = aggregate_outcomes(qa, ["sup_bin", "card_class", "pr_quartile"]).sort_values(
        ["card_class", "pr_quartile", "sup_bin"]
    )
    tbl_sup_card_prompt = aggregate_outcomes(qa, ["prompt_mode", "sup_bin", "card_class"]).sort_values(
        ["prompt_mode", "card_class", "sup_bin"]
    )
    contrast = low_high_contrast_sup_card(tbl_sup_card)

    overall = pd.DataFrame(
        [
            {
                "n_questions_total": int(len(qa)),
                "acc_pct_overall": float(100.0 * qa["is_correct"].mean()),
                "unsure_pct_overall": float(100.0 * qa["is_unsure"].mean()),
                "halluc_pct_overall": float(100.0 * qa["is_hallucination"].mean()),
                "risk_profile_overall_pct": float(
                    100.0 * qa["is_hallucination"].sum() / max(qa["is_hallucination"].sum() + qa["is_unsure"].sum(), 1)
                ),
                "n_models": int(qa["model_name"].nunique()),
                "n_families": int(qa["pattern_family"].nunique()),
            }
        ]
    )

    # Controlled models on aggregated strata.
    strata = build_strata_for_model(qa)
    formula_rhs_base = (
        "C(card_class) + C(sup_bin) + C(pr_quartile) + C(direction) + "
        "C(prompt_mode) + C(model_name) + C(pattern_family)"
    )
    formula_rhs_risk = (
        "C(card_class) * C(sup_bin) + C(pr_quartile) + C(direction) + "
        "C(prompt_mode) + C(model_name) + C(pattern_family)"
    )

    fit_unsure = fit_binomial_share(strata, "unsure_share", "n_questions", formula_rhs_base)
    fit_hall = fit_binomial_share(strata, "halluc_share", "n_questions", formula_rhs_base)
    risk_data = strata[strata["error_pool"] > 0].copy()
    fit_risk = fit_binomial_share(risk_data, "risk_share", "error_pool", formula_rhs_risk)

    coef = pd.concat(
        [
            coef_table(fit_unsure, "unsure_share"),
            coef_table(fit_hall, "halluc_share"),
            coef_table(fit_risk, "risk_share"),
        ],
        ignore_index=True,
    )

    pred_uns = standardized_pred_grid(fit_unsure, strata, "n_questions", CARD_ORDER, SUP_BINS, "unsure_pct")
    pred_hal = standardized_pred_grid(fit_hall, strata, "n_questions", CARD_ORDER, SUP_BINS, "halluc_pct")
    pred_risk = standardized_pred_grid(fit_risk, risk_data, "error_pool", CARD_ORDER, SUP_BINS, "risk_profile_pct")
    pred_grid = pd.concat([pred_uns, pred_hal, pred_risk], ignore_index=True)

    # Save outputs.
    strata.to_csv(args.out_dir / "table_strata_counts.csv", index=False)
    tbl_sup_card.to_csv(args.out_dir / "table_sup_card_descriptive.csv", index=False)
    contrast.to_csv(args.out_dir / "table_sup_card_low_high_contrast.csv", index=False)
    tbl_sup_card_q.to_csv(args.out_dir / "table_sup_card_quartile_descriptive.csv", index=False)
    tbl_sup_card_prompt.to_csv(args.out_dir / "table_sup_card_prompt_descriptive.csv", index=False)
    overall.to_csv(args.out_dir / "table_overall_summary.csv", index=False)
    pred_grid.to_csv(args.out_dir / "table_controlled_predicted_rates_sup_card.csv", index=False)
    coef.to_csv(args.out_dir / "table_controlled_model_coefficients.csv", index=False)

    to_tex_main(contrast, pred_grid, args.out_dir / "paper_table_hallucination_style_main.tex")
    build_paper_draft(
        overall=overall,
        sup_card=tbl_sup_card,
        contrast=contrast,
        pred_grid=pred_grid,
        out_path=args.out_dir / "paper_draft_hallucination_style_section.tex",
    )

    print(f"[info] QA rows used: {len(qa):,}")
    print(f"[info] strata rows: {len(strata):,}")
    print(f"[info] models: {overall.iloc[0]['n_models']}, families: {overall.iloc[0]['n_families']}")
    print(f"[ok] outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
