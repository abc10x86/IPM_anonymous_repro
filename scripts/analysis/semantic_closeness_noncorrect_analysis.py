#!/usr/bin/env python3
"""
Post-hoc semantic-closeness diagnostics for hallucination outputs.

Main evaluation labels remain unchanged. This script analyzes only rows whose
primary label is "hallucination" and assigns a supplementary semantic
closeness category:

- single-answer rows:
    near_miss          if bert_cosine >= 0.85
    weakly_related     if 0.75 <= bert_cosine < 0.85
    unrelated          otherwise

- few/many rows:
    near_miss_partial  if at least one entity pair can be one-to-one matched
                        with pairwise BERTScore >= 0.85
    weakly_related     if no such match exists but max pairwise BERTScore >= 0.75
    unrelated          otherwise

Entity splitting and normalization reuse the same utilities as the primary
validator. Pairwise BERTScore values are read from the precomputed cache used
for entity-level matching.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from entity_set_validation import normalize_entity_text, split_entities
except ModuleNotFoundError:
    raise


DEFAULT_ROOT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
DEFAULT_CACHE_CSV = REPO_ROOT / "analysis_out_entity_validation" / "bertscore_pair_cache_full.csv"
DEFAULT_OUT = REPO_ROOT / "outputs" / "analysis_out_semantic_closeness_primary"
DEFAULT_CACHE_DB = DEFAULT_OUT / "bertscore_pair_cache_full.sqlite"

PROMPT_ORDER = ("few", "zero")
CARD_ORDER = ("single", "few", "many")

NEAR_THRESHOLD = 0.85
WEAK_THRESHOLD = 0.75


def lower(x: str) -> str:
    return str(x or "").strip().lower()


def safe_float(x: str) -> float | None:
    try:
        s = str(x or "").strip()
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def pct(n: int, d: int) -> float:
    return (100.0 * n / d) if d else 0.0


def canon_prompt_mode(x: str) -> str:
    s = lower(x).replace("shot", "").replace("-", "").replace("_", "")
    if s in {"few", "fewshot", "fs"}:
        return "few"
    if s in {"zero", "zeroshot", "zs"}:
        return "zero"
    return lower(x)


def looks_like_result_csv(path: str) -> bool:
    name = os.path.basename(path)
    return "_results" in name and name.endswith(".csv")


def iter_result_files(root: Path) -> List[Path]:
    files = [
        Path(f)
        for f in glob.glob(str(root / "**" / "*_results*.csv"), recursive=True)
        if looks_like_result_csv(f)
    ]
    return sorted(files)


def ensure_cache_db(cache_csv: Path, cache_db: Path) -> None:
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    if cache_db.exists() and cache_db.stat().st_mtime >= cache_csv.stat().st_mtime:
        return

    tmp_db = cache_db.with_suffix(".tmp.sqlite")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF")
    cur.execute("PRAGMA synchronous=OFF")
    cur.execute("PRAGMA temp_store=MEMORY")
    cur.execute("DROP TABLE IF EXISTS scores")
    cur.execute(
        "CREATE TABLE scores (pred TEXT NOT NULL, gold TEXT NOT NULL, score REAL NOT NULL, PRIMARY KEY(pred, gold))"
    )

    batch: List[Tuple[str, str, float]] = []
    with open(cache_csv, newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pred = normalize_entity_text(row.get("pred", ""))
            gold = normalize_entity_text(row.get("gold", ""))
            score = safe_float(row.get("bertscore_f1", ""))
            if not pred or not gold or score is None:
                continue
            batch.append((pred, gold, float(score)))
            if len(batch) >= 50000:
                cur.executemany(
                    "INSERT OR REPLACE INTO scores(pred, gold, score) VALUES (?, ?, ?)",
                    batch,
                )
                conn.commit()
                batch.clear()
        if batch:
            cur.executemany(
                "INSERT OR REPLACE INTO scores(pred, gold, score) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()

    cur.execute("CREATE INDEX IF NOT EXISTS idx_scores_pred_gold ON scores(pred, gold)")
    conn.commit()
    conn.close()
    tmp_db.replace(cache_db)


class PairScoreLookup:
    def __init__(self, cache_db: Path) -> None:
        self.conn = sqlite3.connect(str(cache_db))
        self.conn.row_factory = sqlite3.Row
        self.missing = 0
        self.total = 0

    def scores_for_sets(self, pred_items: List[str], gold_items: List[str]) -> Dict[Tuple[str, str], float]:
        preds = sorted({normalize_entity_text(x) for x in pred_items if normalize_entity_text(x)})
        golds = sorted({normalize_entity_text(x) for x in gold_items if normalize_entity_text(x)})
        if not preds or not golds:
            return {}

        self.total += len(preds) * len(golds)

        pred_placeholders = ",".join("?" for _ in preds)
        gold_placeholders = ",".join("?" for _ in golds)
        sql = (
            f"SELECT pred, gold, score FROM scores "
            f"WHERE pred IN ({pred_placeholders}) AND gold IN ({gold_placeholders})"
        )
        found: Dict[Tuple[str, str], float] = {}
        for row in self.conn.execute(sql, [*preds, *golds]):
            found[(row["pred"], row["gold"])] = float(row["score"])

        exact_pairs = sum(1 for p in preds for g in golds if p == g)
        self.missing += max(0, (len(preds) * len(golds)) - len(found) - exact_pairs)
        return found

    def close(self) -> None:
        self.conn.close()


def max_cardinality_matching_size(adj: List[List[int]], n_left: int, n_right: int) -> int:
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


def classify_single(score: float) -> str:
    if score >= NEAR_THRESHOLD:
        return "near_miss"
    if score >= WEAK_THRESHOLD:
        return "weakly_related"
    return "unrelated"


def classify_multi(pred_items: List[str], gold_items: List[str], lookup: PairScoreLookup) -> Tuple[str, float, float]:
    if not pred_items or not gold_items:
        return "unrelated", 0.0, 0.0

    adj: List[List[int]] = [[] for _ in range(len(pred_items))]
    s_max = 0.0
    found_scores = lookup.scores_for_sets(pred_items, gold_items)

    for i, pred in enumerate(pred_items):
        for j, gold in enumerate(gold_items):
            if pred == gold:
                score = 1.0
            else:
                score = found_scores.get((pred, gold), 0.0)
            if score > s_max:
                s_max = score
            if score >= NEAR_THRESHOLD:
                adj[i].append(j)

    matched = max_cardinality_matching_size(adj, len(pred_items), len(gold_items))
    coverage = matched / len(gold_items) if gold_items else 0.0
    if matched > 0:
        return "near_miss_partial", coverage, s_max
    if s_max >= WEAK_THRESHOLD:
        return "weakly_related", coverage, s_max
    return "unrelated", coverage, s_max


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_single(group_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out = []
    for row in group_rows:
        n = int(row["n_hallucinations"])
        out.append(
            {
                "prompt_mode": row["prompt_mode"],
                "card_class": row["card_class"],
                "n_hallucinations": row["n_hallucinations"],
                "near_miss_n": row["near_miss_n"],
                "near_miss_pct": f"{pct(int(row['near_miss_n']), n):.2f}",
                "weakly_related_n": row["weakly_related_n"],
                "weakly_related_pct": f"{pct(int(row['weakly_related_n']), n):.2f}",
                "unrelated_n": row["unrelated_n"],
                "unrelated_pct": f"{pct(int(row['unrelated_n']), n):.2f}",
                "mean_bert_cosine": f"{(float(row['sum_score']) / n) if n else 0.0:.4f}",
            }
        )
    return out


def summarize_multi(group_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out = []
    for row in group_rows:
        n = int(row["n_hallucinations"])
        out.append(
            {
                "prompt_mode": row["prompt_mode"],
                "card_class": row["card_class"],
                "n_hallucinations": row["n_hallucinations"],
                "near_miss_partial_n": row["near_miss_partial_n"],
                "near_miss_partial_pct": f"{pct(int(row['near_miss_partial_n']), n):.2f}",
                "weakly_related_n": row["weakly_related_n"],
                "weakly_related_pct": f"{pct(int(row['weakly_related_n']), n):.2f}",
                "unrelated_n": row["unrelated_n"],
                "unrelated_pct": f"{pct(int(row['unrelated_n']), n):.2f}",
                "mean_semantic_coverage_pct": f"{(100.0 * float(row['sum_coverage']) / n) if n else 0.0:.2f}",
                "mean_smax": f"{(float(row['sum_smax']) / n) if n else 0.0:.4f}",
                "pair_lookups": row["pair_lookups"],
                "missing_pair_lookups": row["missing_pair_lookups"],
                "missing_pair_rate_pct": f"{pct(int(row['missing_pair_lookups']), int(row['pair_lookups'])):.4f}",
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Semantic-closeness diagnostics on hallucination outputs")
    ap.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--cache-csv", type=Path, default=DEFAULT_CACHE_CSV)
    ap.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    files = iter_result_files(args.root_dir)
    if not files:
        raise RuntimeError(f"No result CSVs found under {args.root_dir}")

    ensure_cache_db(args.cache_csv, args.cache_db)
    lookup = PairScoreLookup(args.cache_db)

    single_stats: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    multi_stats: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    overall = Counter()

    required = {
        "card_class",
        "prompt_mode",
        "answer",
        "model_answer",
        "verdict_primary",
        "bert_cosine",
    }

    for path in files:
        with open(path, newline="", encoding="utf-8", errors="ignore") as fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or [])
            if not required.issubset(fields):
                continue
            for row in reader:
                if lower(row.get("verdict_primary", "")) != "hallucination":
                    continue
                card = lower(row.get("card_class", ""))
                prompt = canon_prompt_mode(row.get("prompt_mode", ""))
                if card not in CARD_ORDER or prompt not in PROMPT_ORDER:
                    continue

                overall["hallucinations"] += 1

                if card == "single":
                    score = safe_float(row.get("bert_cosine", "")) or 0.0
                    category = classify_single(score)
                    agg = single_stats[(prompt, card)]
                    agg["n_hallucinations"] += 1
                    agg[f"{category}_n"] += 1
                    agg["sum_score"] += score
                    overall[f"single_{category}"] += 1
                    overall["single_n"] += 1
                    continue

                pred_items = split_entities(row.get("model_answer", ""))
                gold_items = split_entities(row.get("answer", ""))
                before_total = lookup.total
                before_missing = lookup.missing
                category, coverage, s_max = classify_multi(pred_items, gold_items, lookup)
                pair_lookups = lookup.total - before_total
                missing_pair_lookups = lookup.missing - before_missing

                agg = multi_stats[(prompt, card)]
                agg["n_hallucinations"] += 1
                agg[f"{category}_n"] += 1
                agg["sum_coverage"] += coverage
                agg["sum_smax"] += s_max
                agg["pair_lookups"] += pair_lookups
                agg["missing_pair_lookups"] += missing_pair_lookups
                overall[f"multi_{category}"] += 1
                overall["multi_n"] += 1

    lookup.close()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    single_rows_raw: List[Dict[str, object]] = []
    multi_rows_raw: List[Dict[str, object]] = []

    for prompt in PROMPT_ORDER:
        for card in CARD_ORDER:
            if card == "single":
                agg = single_stats.get((prompt, card))
                if not agg:
                    continue
                single_rows_raw.append(
                    {
                        "prompt_mode": prompt,
                        "card_class": card,
                        "n_hallucinations": agg["n_hallucinations"],
                        "near_miss_n": agg["near_miss_n"],
                        "weakly_related_n": agg["weakly_related_n"],
                        "unrelated_n": agg["unrelated_n"],
                        "sum_score": f"{agg['sum_score']:.6f}",
                    }
                )
            elif card in {"few", "many"}:
                agg = multi_stats.get((prompt, card))
                if not agg:
                    continue
                multi_rows_raw.append(
                    {
                        "prompt_mode": prompt,
                        "card_class": card,
                        "n_hallucinations": agg["n_hallucinations"],
                        "near_miss_partial_n": agg["near_miss_partial_n"],
                        "weakly_related_n": agg["weakly_related_n"],
                        "unrelated_n": agg["unrelated_n"],
                        "sum_coverage": f"{agg['sum_coverage']:.6f}",
                        "sum_smax": f"{agg['sum_smax']:.6f}",
                        "pair_lookups": agg["pair_lookups"],
                        "missing_pair_lookups": agg["missing_pair_lookups"],
                    }
                )

    single_rows = summarize_single(single_rows_raw)
    multi_rows = summarize_multi(multi_rows_raw)

    write_csv(
        args.out_dir / "table_semantic_closeness_single_by_prompt_cardinality.csv",
        single_rows,
        [
            "prompt_mode",
            "card_class",
            "n_hallucinations",
            "near_miss_n",
            "near_miss_pct",
            "weakly_related_n",
            "weakly_related_pct",
            "unrelated_n",
            "unrelated_pct",
            "mean_bert_cosine",
        ],
    )
    write_csv(
        args.out_dir / "table_semantic_closeness_multi_by_prompt_cardinality.csv",
        multi_rows,
        [
            "prompt_mode",
            "card_class",
            "n_hallucinations",
            "near_miss_partial_n",
            "near_miss_partial_pct",
            "weakly_related_n",
            "weakly_related_pct",
            "unrelated_n",
            "unrelated_pct",
            "mean_semantic_coverage_pct",
            "mean_smax",
            "pair_lookups",
            "missing_pair_lookups",
            "missing_pair_rate_pct",
        ],
    )

    summary_lines = [
        f"Hallucination rows analyzed: {overall['hallucinations']}",
        f"Single-answer hallucinations: {overall['single_n']}",
        f"  near_miss: {overall['single_near_miss']} ({pct(overall['single_near_miss'], overall['single_n']):.2f}%)",
        f"  weakly_related: {overall['single_weakly_related']} ({pct(overall['single_weakly_related'], overall['single_n']):.2f}%)",
        f"  unrelated: {overall['single_unrelated']} ({pct(overall['single_unrelated'], overall['single_n']):.2f}%)",
        f"Multi-answer hallucinations: {overall['multi_n']}",
        f"  near_miss_partial: {overall['multi_near_miss_partial']} ({pct(overall['multi_near_miss_partial'], overall['multi_n']):.2f}%)",
        f"  weakly_related: {overall['multi_weakly_related']} ({pct(overall['multi_weakly_related'], overall['multi_n']):.2f}%)",
        f"  unrelated: {overall['multi_unrelated']} ({pct(overall['multi_unrelated'], overall['multi_n']):.2f}%)",
    ]
    with open(args.out_dir / "summary_semantic_closeness.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))
    print(f"Wrote outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
