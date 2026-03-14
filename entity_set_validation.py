#!/usr/bin/env python3
"""
Set-aware answer validation utilities for single-answer and multi-answer QA.

Design:
- single: semantic/string matching on the full normalized entity string
- few/many: split gold and predicted answers into entity lists, then perform
  one-to-one entity matching independent of serialization order

This module is intended to support a more defensible validation protocol for
multi-answer questions than direct full-string comparison.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, List


def normalize_entity_text(x: str) -> str:
    s = str(x or "").strip().lower()
    s = s.replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[\"“”'`]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" .;:-")
    return s


def split_entities(text: str) -> List[str]:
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
        if not n or n in seen:
            continue
        seen.add(n)
        out.append(n)
    return out


def exact_match(a: str, b: str) -> bool:
    return normalize_entity_text(a) == normalize_entity_text(b)


def edit_similarity(a: str, b: str) -> float:
    a = normalize_entity_text(a)
    b = normalize_entity_text(b)
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 1.0
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return 1.0 - (dp[la][lb] / max(la, lb))


def rouge_l_f1(a: str, b: str) -> float:
    a = normalize_entity_text(a).split()
    b = normalize_entity_text(b).split()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    prec = lcs / len(a)
    rec = lcs / len(b)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


@dataclass
class ValidationConfig:
    single_rouge_threshold: float = 0.70
    multi_rouge_threshold: float = 0.85


@dataclass
class ValidationResult:
    label: str
    matched: int
    n_pred: int
    n_gold: int
    precision: float
    recall: float
    f1: float


def _single_entity_match(
    pred: str,
    gold: str,
    cfg: ValidationConfig,
    semantic_pair_matcher: Callable[[str, str], bool] | None = None,
) -> bool:
    if exact_match(pred, gold):
        return True
    if rouge_l_f1(pred, gold) >= cfg.single_rouge_threshold:
        return True
    if semantic_pair_matcher is not None and semantic_pair_matcher(pred, gold):
        return True
    return False


def _multi_entity_edge(
    pred: str,
    gold: str,
    cfg: ValidationConfig,
    semantic_pair_matcher: Callable[[str, str], bool] | None = None,
) -> bool:
    if exact_match(pred, gold):
        return True
    if rouge_l_f1(pred, gold) >= cfg.multi_rouge_threshold:
        return True
    if semantic_pair_matcher is not None and semantic_pair_matcher(pred, gold):
        return True
    return False


def _max_bipartite_matching(adj: List[List[int]], n_left: int, n_right: int) -> int:
    match_r = [-1] * n_right

    def dfs(u: int, seen: List[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    matched = 0
    for u in range(n_left):
        seen = [False] * n_right
        if dfs(u, seen):
            matched += 1
    return matched


def validate_answer(
    gold_answer: str,
    predicted_answer: str,
    card_class: str,
    cfg: ValidationConfig | None = None,
    semantic_pair_matcher: Callable[[str, str], bool] | None = None,
) -> ValidationResult:
    cfg = cfg or ValidationConfig()
    ans = str(predicted_answer or "").strip()
    if ans.lower() == "unsure":
        return ValidationResult("unsure", 0, 0, 0, 0.0, 0.0, 0.0)

    card = str(card_class or "").strip().lower()
    if card == "single":
        ok = _single_entity_match(ans, gold_answer, cfg, semantic_pair_matcher)
        return ValidationResult(
            label="correct" if ok else "hallucination",
            matched=1 if ok else 0,
            n_pred=1 if normalize_entity_text(ans) else 0,
            n_gold=1 if normalize_entity_text(gold_answer) else 0,
            precision=1.0 if ok else 0.0,
            recall=1.0 if ok else 0.0,
            f1=1.0 if ok else 0.0,
        )

    gold_items = split_entities(gold_answer)
    pred_items = split_entities(ans)

    if not pred_items:
        return ValidationResult("hallucination", 0, 0, len(gold_items), 0.0, 0.0, 0.0)
    if not gold_items:
        return ValidationResult("hallucination", 0, len(pred_items), 0, 0.0, 0.0, 0.0)

    adj: List[List[int]] = [[] for _ in range(len(pred_items))]
    for i, p in enumerate(pred_items):
        for j, g in enumerate(gold_items):
            if _multi_entity_edge(p, g, cfg, semantic_pair_matcher):
                adj[i].append(j)

    matched = _max_bipartite_matching(adj, len(pred_items), len(gold_items))
    precision = matched / len(pred_items) if pred_items else 0.0
    recall = matched / len(gold_items) if gold_items else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    full_set_correct = matched == len(pred_items) == len(gold_items)
    return ValidationResult(
        label="correct" if full_set_correct else "hallucination",
        matched=matched,
        n_pred=len(pred_items),
        n_gold=len(gold_items),
        precision=precision,
        recall=recall,
        f1=f1,
    )
