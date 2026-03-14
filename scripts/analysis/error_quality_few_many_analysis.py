#!/usr/bin/env python3
"""
Qualitative error analysis focused on selected cardinality classes.

This script:
1) loads model-result CSVs from a result root (preferring UPDATED files when duplicated),
2) reproduces the paper's correctness logic (correct / unsure / non-correct),
3) analyzes non-correct answers with a practical reason taxonomy,
4) exports summary tables and concrete examples, including prompt x cardinality-group
   tables with one representative example per error category.

No pandas dependency: pure Python CSV processing.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ROOT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
DEFAULT_OUT = REPO_ROOT / "outputs" / "analysis_out_error_quality"

PROMPT_ORDER = ("few", "zero")
CARD_LEVEL_ORDER = ("single", "few", "many")
REASON_ORDER = (
    "wrong_entity_set_no_overlap",
    "single_wrong_entity_no_overlap",
    "explicit_unsure",
    "empty_output",
    "non_atomic_explanatory_answer",
    "partial_with_extra_wrong_entities",
    "partial_single_item_only",
    "partial_incomplete_list",
    "semantic_near_miss_alias_or_variant",
    "refusal_or_unsure_with_explanation",
    "ordering_or_format_mismatch",
)


def safe_float(x: str) -> float | None:
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == "":
            return None
        return float(s)
    except Exception:
        return None


def canon_prompt_mode(x: str) -> str:
    s = str(x).strip().lower().replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return str(x).strip().lower()


def lower(x: str) -> str:
    return str(x).strip().lower()


def strict_unsure_token(answer: str) -> bool:
    return re.fullmatch(r"_?unsure", lower(answer)) is not None


def starts_with_unsure(answer: str) -> bool:
    return re.match(r"^_?unsure\b", lower(answer)) is not None


def looks_like_refusal(answer: str) -> bool:
    s = lower(answer)
    patterns = [
        r"\bi (do not|don't) know\b",
        r"\bi (cannot|can't|could not|couldn't)\b",
        r"\bnot sure\b",
        r"\bno information\b",
        r"\bunknown\b",
        r"\bunable to\b",
    ]
    return any(re.search(p, s) for p in patterns)


def normalize_entity_text(x: str) -> str:
    s = str(x).strip().lower()
    s = s.replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[\"“”'`]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" .;:-")
    return s


def split_entities(text: str) -> List[str]:
    """
    Heuristic list splitter for gold/predicted answer strings.
    It is intentionally simple and robust (used for qualitative buckets).
    """
    raw = str(text or "").strip()
    if not raw:
        return []

    s = raw.replace("\n", ", ").replace(";", ", ")
    if "," in s:
        s = re.sub(r"\s+\band\b\s+", ", ", s, flags=re.IGNORECASE)
    parts = [p.strip() for p in s.split(",") if p.strip()]

    out: List[str] = []
    seen = set()
    for p in parts:
        p = re.sub(r"^(and|or)\s+", "", p, flags=re.IGNORECASE).strip()
        p = re.sub(r"^[\-\u2013\u2022\(\)\d\.\)\(]+\s*", "", p).strip()
        n = normalize_entity_text(p)
        if not n:
            continue
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    return out


def is_non_atomic_explanatory(answer: str) -> bool:
    s = str(answer or "").strip()
    if not s:
        return False
    n_words = len(re.findall(r"[A-Za-z0-9]+", s))
    has_sentence = "." in s or "?" in s or "!" in s
    return n_words >= 20 and has_sentence


def int_or_none(x: str) -> int | None:
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == "":
            return None
        return int(float(s))
    except Exception:
        return None


def classify_reason(row: Dict[str, str], label_mode: str = "legacy") -> str:
    """
    Classify non-correct answers into practical qualitative buckets.
    """
    ans = str(row.get("model_answer", "") or "")
    gold = str(row.get("answer", "") or "")

    v_bert = lower(row.get("verdict_bert_cosine", ""))
    v_rouge = lower(row.get("verdict_rouge_l", ""))
    v_exact = lower(row.get("verdict_exact_match", ""))

    v_primary = lower(row.get("verdict_primary", ""))
    verdict_unsure = (
        (v_primary == "unsure")
        or (v_bert == "unsure")
        or (v_rouge == "unsure")
        or (v_exact == "unsure")
    )
    if strict_unsure_token(ans) or verdict_unsure:
        return "explicit_unsure"
    if starts_with_unsure(ans) or looks_like_refusal(ans):
        return "refusal_or_unsure_with_explanation"
    if str(ans).strip() == "":
        return "empty_output"

    if is_non_atomic_explanatory(ans):
        # Keep this high priority because it is a recurring practical failure:
        # model gives narrative text instead of an entity list.
        return "non_atomic_explanatory_answer"

    gold_items = split_entities(gold)
    pred_items = split_entities(ans)
    gset, pset = set(gold_items), set(pred_items)

    if label_mode == "primary":
        g_n = int_or_none(row.get("primary_n_gold"))
        p_n = int_or_none(row.get("primary_n_pred"))
        overlap = int_or_none(row.get("primary_matched"))
    else:
        g_n = None
        p_n = None
        overlap = None

    if g_n is None:
        g_n = len(gset)
    if p_n is None:
        p_n = len(pset)
    if overlap is None:
        overlap = len(gset & pset)

    bert = safe_float(row.get("bert_cosine", ""))
    rouge = safe_float(row.get("rouge_l", ""))
    jacc = safe_float(row.get("jaccard_sim", ""))

    if overlap > 0:
        if p_n == 1 and g_n >= 2:
            return "partial_single_item_only"
        if p_n < g_n:
            return "partial_incomplete_list"
        extras = max(0, p_n - overlap)
        if extras > 0:
            return "partial_with_extra_wrong_entities"
        return "ordering_or_format_mismatch"

    # No overlap by exact normalized entities.
    near_semantic = (
        (bert is not None and bert >= 0.70)
        or (rouge is not None and rouge >= 0.50)
        or (jacc is not None and jacc >= 0.20)
    )
    if near_semantic:
        return "semantic_near_miss_alias_or_variant"
    if p_n >= 2:
        return "wrong_entity_set_no_overlap"
    return "single_wrong_entity_no_overlap"


def looks_like_result_csv(path: str) -> bool:
    name = os.path.basename(path)
    if "_results" not in name or not name.endswith(".csv"):
        return False
    return True


def dedupe_result_files(files: Iterable[str]) -> List[str]:
    """
    Prefer *_UPDATED_CARD_AND_QUARTILES.csv when both updated and non-updated
    versions exist for the same base result file.
    """
    best: Dict[str, str] = {}
    score: Dict[str, int] = {}

    for f in files:
        name = os.path.basename(f)
        base = name.replace("_UPDATED_CARD_AND_QUARTILES", "")
        s = 1 if "_UPDATED_CARD_AND_QUARTILES" in name else 0
        if (base not in best) or (s > score[base]):
            best[base] = f
            score[base] = s
    return sorted(best.values())


def load_rows(files: List[str], card_target: set[str], label_mode: str = "legacy") -> Tuple[List[Dict[str, str]], Counter]:
    rows: List[Dict[str, str]] = []
    stats = Counter()

    for f in files:
        with open(f, newline="", encoding="utf-8", errors="ignore") as fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or [])
            needed = {"card_class", "answer", "model_answer", "prompt_mode", "question"}
            verdict_needed = {"verdict_bert_cosine", "verdict_rouge_l"}
            if label_mode == "primary":
                verdict_needed = {"verdict_primary"}
            if not needed.issubset(fields) or not verdict_needed.issubset(fields):
                stats["file_skipped_missing_columns"] += 1
                continue

            for row in reader:
                card = lower(row.get("card_class", ""))
                if card not in card_target:
                    continue
                row["_source_file"] = os.path.basename(f)
                row["_prompt_mode"] = canon_prompt_mode(row.get("prompt_mode", ""))
                rows.append(row)
                stats["rows_loaded_target_card"] += 1

    return rows, stats


def is_correct_like_pipeline(row: Dict[str, str], label_mode: str = "legacy") -> Tuple[bool, bool]:
    ans = str(row.get("model_answer", "") or "")
    if label_mode == "primary":
        v_primary = lower(row.get("verdict_primary", ""))
        is_unsure = strict_unsure_token(ans) or (v_primary == "unsure")
        is_correct = (v_primary == "correct") and (not is_unsure)
        return is_correct, is_unsure

    v_bert = lower(row.get("verdict_bert_cosine", ""))
    v_rouge = lower(row.get("verdict_rouge_l", ""))
    v_exact = lower(row.get("verdict_exact_match", ""))

    is_unsure = strict_unsure_token(ans) or (v_bert == "unsure") or (v_rouge == "unsure") or (v_exact == "unsure")
    is_correct = ((v_bert == "correct") or (v_rouge == "correct")) and (not is_unsure)
    return is_correct, is_unsure


def pct(n: int, d: int) -> float:
    return (100.0 * n / d) if d else 0.0


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Qualitative error analysis for selected cardinality classes")
    ap.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--cards",
        type=str,
        default="few,many",
        help="Comma-separated cardinalities to analyze. E.g., single OR few,many OR single,few,many",
    )
    ap.add_argument("--max-examples-per-reason", type=int, default=6)
    ap.add_argument(
        "--label-mode",
        type=str,
        default="primary",
        choices=("legacy", "primary"),
        help="Use legacy verdict columns or verdict_primary from the relabeled outputs.",
    )
    args = ap.parse_args()

    cards_list = [c.strip().lower() for c in str(args.cards).split(",") if c.strip()]
    cards_list = [c for c in cards_list if c in CARD_LEVEL_ORDER]
    if not cards_list:
        raise ValueError("No valid cards selected. Use one or more of: single,few,many")
    card_target = set(cards_list)
    card_order = tuple(c for c in CARD_LEVEL_ORDER if c in card_target)
    card_tag = "_".join(card_order)

    # Cardinality groups used in the prompt-vs-cardinality table.
    # If both few and many are selected, include an aggregate >1 group.
    card_group_order: List[str] = list(card_order)
    card_group_members: Dict[str, set[str]] = {c: {c} for c in card_order}
    if {"few", "many"}.issubset(card_target):
        gt1_label = ">1 (few+many)"
        card_group_order.append(gt1_label)
        card_group_members[gt1_label] = {"few", "many"}

    all_files = [
        f
        for f in glob.glob(str(args.root_dir / "**" / "*_results*.csv"), recursive=True)
        if looks_like_result_csv(f)
    ]
    files = dedupe_result_files(all_files)

    rows, load_stats = load_rows(files, card_target, label_mode=args.label_mode)
    if not rows:
        raise RuntimeError(f"No result rows found for selected cards: {card_tag}")

    n_total = 0
    n_correct = 0
    n_unsure = 0
    n_error = 0

    by_card_total = Counter()
    by_card_error = Counter()
    by_prompt_total = Counter()
    by_prompt_error = Counter()
    by_prompt_group_total = Counter()
    by_prompt_group_error = Counter()

    reason_counter = Counter()
    reason_by_card = Counter()
    reason_by_prompt_card = Counter()
    reason_by_prompt_group = Counter()
    reason_by_family_dir = Counter()

    examples_by_reason: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    one_example_by_prompt_group_reason: Dict[Tuple[str, str, str], Dict[str, str]] = {}

    for row in rows:
        n_total += 1
        card = lower(row.get("card_class", ""))
        prompt = row.get("_prompt_mode", "")
        family = str(row.get("pattern_family", "")).strip()
        direction = str(row.get("direction", "")).strip()
        if not family or not direction:
            # fallback from file naming if columns are absent
            sf = row.get("_source_file", "")
            m = re.match(r"^(.+?)_QA_(SOs|SsO)__", sf)
            if m:
                family = m.group(1)
                direction = m.group(2)

        by_card_total[card] += 1
        by_prompt_total[prompt] += 1
        for group_name, members in card_group_members.items():
            if card in members:
                by_prompt_group_total[(prompt, group_name)] += 1

        is_correct, is_unsure = is_correct_like_pipeline(row, label_mode=args.label_mode)
        if is_correct:
            n_correct += 1
            continue

        n_error += 1
        by_card_error[card] += 1
        by_prompt_error[prompt] += 1
        if is_unsure:
            n_unsure += 1

        reason = classify_reason(row, label_mode=args.label_mode)
        reason_counter[reason] += 1
        reason_by_card[(card, reason)] += 1
        reason_by_prompt_card[(prompt, card, reason)] += 1
        reason_by_family_dir[(family, direction, reason)] += 1
        for group_name, members in card_group_members.items():
            if card in members:
                by_prompt_group_error[(prompt, group_name)] += 1
                reason_by_prompt_group[(prompt, group_name, reason)] += 1

        ex_list = examples_by_reason[reason]
        ex_row = {
            "reason": reason,
            "card_class": card,
            "prompt_mode": prompt,
            "pattern_family": family,
            "direction": direction,
            "predicate": str(row.get("predicate", "")),
            "question": str(row.get("question", "")),
            "gold_answer": str(row.get("answer", "")),
            "model_answer": str(row.get("model_answer", "")),
            "verdict_bert_cosine": str(row.get("verdict_bert_cosine", "")),
            "verdict_rouge_l": str(row.get("verdict_rouge_l", "")),
            "verdict_primary": str(row.get("verdict_primary", "")),
            "bert_cosine": str(row.get("bert_cosine", "")),
            "rouge_l": str(row.get("rouge_l", "")),
            "primary_matched": str(row.get("primary_matched", "")),
            "primary_n_pred": str(row.get("primary_n_pred", "")),
            "primary_n_gold": str(row.get("primary_n_gold", "")),
            "source_file": str(row.get("_source_file", "")),
        }
        if len(ex_list) < args.max_examples_per_reason:
            ex_list.append(dict(ex_row))

        for group_name, members in card_group_members.items():
            if card not in members:
                continue
            key = (prompt, group_name, reason)
            if key not in one_example_by_prompt_group_reason:
                one_example_by_prompt_group_reason[key] = dict(ex_row)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Overall reason table
    overall_rows = []
    for reason, c in reason_counter.most_common():
        overall_rows.append(
            {
                "reason": reason,
                "n_errors": c,
                "pct_of_errors": f"{pct(c, n_error):.2f}",
                "pct_of_all_selected": f"{pct(c, n_total):.2f}",
            }
        )
    write_csv(
        out_dir / f"table_error_reasons_overall_{card_tag}.csv",
        overall_rows,
        ["reason", "n_errors", "pct_of_errors", "pct_of_all_selected"],
    )

    # 2) Reason by cardinality
    by_card_rows = []
    for card in card_order:
        total_c = by_card_total[card]
        err_c = by_card_error[card]
        for reason, c in sorted(
            ((r, n) for (cc, r), n in reason_by_card.items() if cc == card),
            key=lambda x: x[1],
            reverse=True,
        ):
            by_card_rows.append(
                {
                    "card_class": card,
                    "n_total": total_c,
                    "n_errors": err_c,
                    "error_rate_pct": f"{pct(err_c, total_c):.2f}",
                    "reason": reason,
                    "n_reason": c,
                    "pct_within_card_errors": f"{pct(c, err_c):.2f}",
                }
            )
    write_csv(
        out_dir / f"table_error_reasons_by_cardinality_{card_tag}.csv",
        by_card_rows,
        ["card_class", "n_total", "n_errors", "error_rate_pct", "reason", "n_reason", "pct_within_card_errors"],
    )

    # 3) Reason by prompt x card
    by_prompt_card_rows = []
    for prompt in PROMPT_ORDER:
        for card in card_order:
            err = sum(v for (p, c, _), v in reason_by_prompt_card.items() if p == prompt and c == card)
            tot = 0
            # total rows by prompt+card
            for row in rows:
                if row.get("_prompt_mode", "") == prompt and lower(row.get("card_class", "")) == card:
                    tot += 1
            for reason, c in sorted(
                ((r, n) for (p, cc, r), n in reason_by_prompt_card.items() if p == prompt and cc == card),
                key=lambda x: x[1],
                reverse=True,
            ):
                by_prompt_card_rows.append(
                    {
                        "prompt_mode": prompt,
                        "card_class": card,
                        "n_total": tot,
                        "n_errors": err,
                        "error_rate_pct": f"{pct(err, tot):.2f}",
                        "reason": reason,
                        "n_reason": c,
                        "pct_within_prompt_card_errors": f"{pct(c, err):.2f}",
                    }
                )
    write_csv(
        out_dir / f"table_error_reasons_by_prompt_cardinality_{card_tag}.csv",
        by_prompt_card_rows,
        [
            "prompt_mode",
            "card_class",
            "n_total",
            "n_errors",
            "error_rate_pct",
            "reason",
            "n_reason",
            "pct_within_prompt_card_errors",
        ],
    )

    # 3b) Reason by prompt x cardinality-group with one example per reason
    # Includes aggregate >1 (few+many) if both few and many are selected.
    reason_order_in_data = [r for r in REASON_ORDER if r in reason_counter]
    for r in sorted(reason_counter.keys()):
        if r not in reason_order_in_data:
            reason_order_in_data.append(r)

    by_prompt_group_example_rows = []
    for prompt in PROMPT_ORDER:
        for group_name in card_group_order:
            tot = by_prompt_group_total[(prompt, group_name)]
            err = by_prompt_group_error[(prompt, group_name)]
            if tot == 0:
                continue
            for reason in reason_order_in_data:
                c = reason_by_prompt_group[(prompt, group_name, reason)]
                ex = one_example_by_prompt_group_reason.get((prompt, group_name, reason), {})
                by_prompt_group_example_rows.append(
                    {
                        "prompt_mode": prompt,
                        "card_group": group_name,
                        "n_total": tot,
                        "n_errors": err,
                        "error_rate_pct": f"{pct(err, tot):.2f}",
                        "reason": reason,
                        "n_reason": c,
                        "pct_within_prompt_group_errors": f"{pct(c, err):.2f}",
                        "pct_of_prompt_group_total": f"{pct(c, tot):.2f}",
                        "example_card_class": ex.get("card_class", ""),
                        "example_pattern_family": ex.get("pattern_family", ""),
                        "example_direction": ex.get("direction", ""),
                        "example_predicate": ex.get("predicate", ""),
                        "example_question": ex.get("question", ""),
                        "example_gold_answer": ex.get("gold_answer", ""),
                        "example_model_answer": ex.get("model_answer", ""),
                        "example_verdict_bert": ex.get("verdict_bert_cosine", ""),
                        "example_verdict_rouge": ex.get("verdict_rouge_l", ""),
                        "example_verdict_primary": ex.get("verdict_primary", ""),
                        "example_source_file": ex.get("source_file", ""),
                    }
                )
    write_csv(
        out_dir / f"table_error_reasons_by_prompt_card_group_with_examples_{card_tag}.csv",
        by_prompt_group_example_rows,
        [
            "prompt_mode",
            "card_group",
            "n_total",
            "n_errors",
            "error_rate_pct",
            "reason",
            "n_reason",
            "pct_within_prompt_group_errors",
            "pct_of_prompt_group_total",
            "example_card_class",
            "example_pattern_family",
            "example_direction",
            "example_predicate",
            "example_question",
            "example_gold_answer",
            "example_model_answer",
            "example_verdict_bert",
            "example_verdict_rouge",
            "example_verdict_primary",
            "example_source_file",
        ],
    )

    # 4) Top family-direction-reason concentrations
    fam_rows = []
    for (fam, direction, reason), c in reason_by_family_dir.most_common(120):
        fam_rows.append(
            {
                "pattern_family": fam,
                "direction": direction,
                "reason": reason,
                "n_reason": c,
                "pct_of_all_errors": f"{pct(c, n_error):.2f}",
            }
        )
    write_csv(
        out_dir / f"table_error_reasons_top_family_direction_{card_tag}.csv",
        fam_rows,
        ["pattern_family", "direction", "reason", "n_reason", "pct_of_all_errors"],
    )

    # 5) Examples
    example_rows: List[Dict[str, str]] = []
    for reason, exs in sorted(examples_by_reason.items(), key=lambda kv: (-reason_counter[kv[0]], kv[0])):
        for i, ex in enumerate(exs, start=1):
            rec = dict(ex)
            rec["example_id"] = str(i)
            example_rows.append(rec)
    write_csv(
        out_dir / f"table_error_reason_examples_{card_tag}.csv",
        example_rows,
        [
            "reason",
            "example_id",
            "card_class",
            "prompt_mode",
            "pattern_family",
            "direction",
            "predicate",
            "question",
            "gold_answer",
            "model_answer",
            "verdict_bert_cosine",
            "verdict_rouge_l",
            "verdict_primary",
            "bert_cosine",
            "rouge_l",
            "primary_matched",
            "primary_n_pred",
            "primary_n_gold",
            "source_file",
        ],
    )

    # 6) Compact summary for quick reporting
    summary_txt = out_dir / f"summary_error_quality_{card_tag}.txt"
    with open(summary_txt, "w", encoding="utf-8") as fh:
        fh.write(f"Error-quality analysis summary ({card_tag})\n")
        fh.write("=========================================\n")
        fh.write(f"Result files considered: {len(files)} (from {len(all_files)} discovered)\n")
        fh.write(f"Rows loaded ({card_tag}): {n_total}\n")
        fh.write(f"Correct: {n_correct} ({pct(n_correct, n_total):.2f}%)\n")
        fh.write(f"Non-correct: {n_error} ({pct(n_error, n_total):.2f}%)\n")
        fh.write(f"Unsure (strict, pipeline definition): {n_unsure} ({pct(n_unsure, n_total):.2f}%)\n")
        fh.write("\nTop error reasons:\n")
        for reason, c in reason_counter.most_common(12):
            fh.write(f" - {reason}: {c} ({pct(c, n_error):.2f}% of non-correct)\n")
        fh.write("\nError rates by cardinality:\n")
        for card in card_order:
            fh.write(
                f" - {card}: total={by_card_total[card]}, errors={by_card_error[card]}, "
                f"error_rate={pct(by_card_error[card], by_card_total[card]):.2f}%\n"
            )
        fh.write("\nError rates by prompt:\n")
        for p in PROMPT_ORDER:
            fh.write(
                f" - {p}: total={by_prompt_total[p]}, errors={by_prompt_error[p]}, "
                f"error_rate={pct(by_prompt_error[p], by_prompt_total[p]):.2f}%\n"
            )
        fh.write("\nLoading stats:\n")
        for k, v in sorted(load_stats.items()):
            fh.write(f" - {k}: {v}\n")

    print(f"[ok] wrote: {out_dir}")
    print(f"[ok] summary: {summary_txt}")


if __name__ == "__main__":
    main()
