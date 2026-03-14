from __future__ import annotations

import pandas as pd


def lower_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def is_unsure_token(s: pd.Series) -> pd.Series:
    return lower_series(s).str.match(r"^_?unsure$")


def classify_outcomes(df: pd.DataFrame, label_mode: str = "legacy") -> pd.DataFrame:
    """
    Add outcome flags:
      - is_correct
      - is_unsure
      - is_hallucination

    label_mode:
      * legacy  -> old paper rule from verdict_bert_cosine OR verdict_rouge_l
      * primary -> new verdict_primary column from set-aware validation
    """
    out = df.copy()

    if label_mode == "primary":
        if "verdict_primary" not in out.columns:
            raise KeyError("verdict_primary column not found for label_mode='primary'")
        label = lower_series(out["verdict_primary"])
        is_unsure = label == "unsure"
        is_correct = label == "correct"
        is_hall = label == "hallucination"
    elif label_mode == "legacy":
        ans = out["model_answer"] if "model_answer" in out.columns else ""
        v_bert = out["verdict_bert_cosine"] if "verdict_bert_cosine" in out.columns else ""
        v_rouge = out["verdict_rouge_l"] if "verdict_rouge_l" in out.columns else ""
        v_exact = out["verdict_exact_match"] if "verdict_exact_match" in out.columns else ""

        ans_l = lower_series(pd.Series(ans))
        b = lower_series(pd.Series(v_bert))
        r = lower_series(pd.Series(v_rouge))
        e = lower_series(pd.Series(v_exact))

        is_unsure = is_unsure_token(ans_l) | (b == "unsure") | (r == "unsure") | (e == "unsure")
        is_correct = ((b == "correct") | (r == "correct")) & (~is_unsure)
        is_hall = (~is_unsure) & (~is_correct)
    else:
        raise ValueError(f"Unsupported label_mode: {label_mode}")

    out["is_unsure"] = is_unsure.astype(int)
    out["is_correct"] = is_correct.astype(int)
    out["is_hallucination"] = is_hall.astype(int)
    return out
