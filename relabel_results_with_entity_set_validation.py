#!/usr/bin/env python3
"""
Relabel stored QA result CSVs with a set-aware primary validation rule.

The script mirrors the input folder structure into a new output root and
appends the following columns to each CSV:

  - verdict_primary
  - primary_correct
  - primary_unsure
  - primary_precision
  - primary_recall
  - primary_f1
  - primary_matched
  - primary_n_pred
  - primary_n_gold

Primary validation rule:
  * single: exact normalized match OR ROUGE-L OR BERTScore entity match
  * few/many: split into normalized entity sets, perform one-to-one matching
    independent of list order, and mark correct only if the full set is
    recovered (precision = recall = 1)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplcache"))

from entity_set_validation import (
    ValidationConfig,
    normalize_entity_text,
    rouge_l_f1,
    split_entities,
    validate_answer,
)


ROOT_DEFAULT = REPO_ROOT / "Result per pattern"
OUT_DEFAULT = REPO_ROOT / "Result per pattern PRIMARY_VALIDATED_BERTSET"
CACHE_DEFAULT = REPO_ROOT / "analysis_out_entity_validation" / "bertscore_pair_cache_full.csv"
SUMMARY_DEFAULT = REPO_ROOT / "analysis_out_entity_validation" / "relabel_summary.json"


class BERTScorePairMatcher:
    def __init__(
        self,
        model_type: str,
        threshold: float,
        batch_size: int,
        score_chunk_size: int,
        device: str,
        cache_path: Path,
        rescale_with_baseline: bool = False,
    ) -> None:
        self.threshold = threshold
        self.batch_size = batch_size
        self.score_chunk_size = max(score_chunk_size, batch_size)
        self.model_type = model_type
        self.device = device
        self.rescale_with_baseline = rescale_with_baseline
        self.worker_path = Path(__file__).with_name("bertscore_chunk_worker.py")
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: Dict[Tuple[str, str], float] = {}
        self._load_cache()

    @staticmethod
    def make_key(pred: str, gold: str) -> Tuple[str, str]:
        return (normalize_entity_text(pred), normalize_entity_text(gold))

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with open(self.cache_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    key = (row["pred"], row["gold"])
                    self.cache[key] = float(row["bertscore_f1"])
                except Exception:
                    continue

    def has(self, pred: str, gold: str) -> bool:
        return self.make_key(pred, gold) in self.cache

    def match(self, pred: str, gold: str) -> bool:
        return self.cache.get(self.make_key(pred, gold), 0.0) >= self.threshold

    def _score_chunk_subprocess(self, chunk: List[Tuple[str, str]]) -> List[float]:
        with tempfile.TemporaryDirectory(prefix="bertscore_chunk_") as tmpdir:
            tmpdir_path = Path(tmpdir)
            inp = tmpdir_path / "pairs.csv"
            out = tmpdir_path / "scores.csv"
            with inp.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["pred", "gold"])
                writer.writerows(chunk)

            cmd = [
                sys.executable,
                str(self.worker_path),
                "--input-csv",
                str(inp),
                "--output-csv",
                str(out),
                "--model-type",
                self.model_type,
                "--batch-size",
                str(self.batch_size),
                "--progress-step",
                str(self.score_chunk_size),
                "--device",
                self.device,
            ]
            if self.rescale_with_baseline:
                cmd.append("--rescale-with-baseline")

            env = os.environ.copy()
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplcache"))
            subprocess.run(
                cmd,
                check=True,
                env=env,
            )

            scores: List[float] = []
            with out.open(newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    scores.append(float(row["bertscore_f1"]))
            if len(scores) != len(chunk):
                raise RuntimeError(
                    f"BERTScore worker returned {len(scores)} scores for {len(chunk)} pairs"
                )
            return scores

    def _score_chunk_resilient(self, chunk: List[Tuple[str, str]]) -> List[float]:
        try:
            return self._score_chunk_subprocess(chunk)
        except Exception:
            if len(chunk) == 1:
                pred, gold = chunk[0]
                print(f"  warning: BERTScore failed for one pair; assigning 0.0 :: {pred!r} :: {gold!r}")
                return [0.0]
            mid = len(chunk) // 2
            return self._score_chunk_resilient(chunk[:mid]) + self._score_chunk_resilient(chunk[mid:])

    def prime(self, pairs: Iterable[Tuple[str, str]]) -> int:
        unknown = []
        for pred, gold in pairs:
            key = self.make_key(pred, gold)
            if not key[0] or not key[1]:
                self.cache[key] = 0.0
                continue
            if key not in self.cache:
                unknown.append(key)

        if not unknown:
            return 0

        write_header = not self.cache_path.exists()
        with open(self.cache_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(["pred", "gold", "bertscore_f1"])

            total = len(unknown)
            done = 0
            for start in range(0, total, self.score_chunk_size):
                chunk = unknown[start : start + self.score_chunk_size]
                f1 = self._score_chunk_resilient(chunk)
                for (pred, gold), score in zip(chunk, f1):
                    val = float(score)
                    self.cache[(pred, gold)] = val
                    writer.writerow([pred, gold, f"{val:.10f}"])
                    done += 1
                del f1
                gc.collect()
                print(f"  cached BERTScore pairs: {done}/{total}")
        return total


def iter_result_files(
    root: Path,
    pattern: str | None = None,
    exclude_patterns: List[str] | None = None,
) -> List[Path]:
    files = sorted(p for p in root.rglob("*.csv"))
    if pattern:
        files = [p for p in files if pattern in str(p)]
    if exclude_patterns:
        files = [
            p for p in files
            if not any(excl in str(p) for excl in exclude_patterns)
        ]
    return files


def collect_unknown_pairs(rows: List[dict], cfg: ValidationConfig, matcher: BERTScorePairMatcher) -> List[Tuple[str, str]]:
    pairs: set[Tuple[str, str]] = set()
    for row in rows:
        ans = str(row.get("model_answer", "") or "").strip()
        if ans.lower() == "unsure":
            continue
        gold = str(row.get("answer", "") or "")
        card = str(row.get("card_class", "") or "").strip().lower()

        if card == "single":
            if normalize_entity_text(ans) and normalize_entity_text(gold):
                if normalize_entity_text(ans) != normalize_entity_text(gold):
                    if rouge_l_f1(ans, gold) < cfg.single_rouge_threshold:
                        if not matcher.has(ans, gold):
                            pairs.add((ans, gold))
            continue

        gold_items = split_entities(gold)
        pred_items = split_entities(ans)
        for p in pred_items:
            for g in gold_items:
                if normalize_entity_text(p) == normalize_entity_text(g):
                    continue
                if rouge_l_f1(p, g) >= cfg.multi_rouge_threshold:
                    continue
                if not matcher.has(p, g):
                    pairs.add((p, g))
    return sorted(pairs)


def process_file(
    src_path: Path,
    dst_path: Path,
    cfg: ValidationConfig,
    matcher: BERTScorePairMatcher,
) -> Counter:
    with open(src_path, newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    total_rows = len(rows)
    print(f"Loaded {total_rows} rows from {src_path.name}")

    needed_pairs = collect_unknown_pairs(rows, cfg, matcher)
    if needed_pairs:
        print(f"Priming {len(needed_pairs)} unknown entity pairs for {src_path.name}")
        matcher.prime(needed_pairs)

    extra_fields = [
        "verdict_primary",
        "primary_correct",
        "primary_unsure",
        "primary_precision",
        "primary_recall",
        "primary_f1",
        "primary_matched",
        "primary_n_pred",
        "primary_n_gold",
    ]
    out_fields = fieldnames + [f for f in extra_fields if f not in fieldnames]
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    with open(dst_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            result = validate_answer(
                gold_answer=row.get("answer", ""),
                predicted_answer=row.get("model_answer", ""),
                card_class=row.get("card_class", ""),
                cfg=cfg,
                semantic_pair_matcher=matcher.match,
            )
            row["verdict_primary"] = result.label
            row["primary_correct"] = int(result.label == "correct")
            row["primary_unsure"] = int(result.label == "unsure")
            row["primary_precision"] = f"{result.precision:.10f}"
            row["primary_recall"] = f"{result.recall:.10f}"
            row["primary_f1"] = f"{result.f1:.10f}"
            row["primary_matched"] = result.matched
            row["primary_n_pred"] = result.n_pred
            row["primary_n_gold"] = result.n_gold
            writer.writerow(row)
            stats[result.label] += 1
            stats["rows"] += 1
            if idx % 5000 == 0 or idx == total_rows:
                print(f"  validated rows: {idx}/{total_rows}")
    return stats


def run(args: argparse.Namespace) -> None:
    cfg = ValidationConfig(
        single_rouge_threshold=args.single_rouge_threshold,
        multi_rouge_threshold=args.multi_rouge_threshold,
    )
    matcher = BERTScorePairMatcher(
        model_type=args.model_type,
        threshold=args.bertscore_threshold,
        batch_size=args.batch_size,
        score_chunk_size=args.score_chunk_size,
        device=args.device,
        cache_path=args.cache_path,
        rescale_with_baseline=args.rescale_with_baseline,
    )

    all_files = iter_result_files(args.root_dir, args.pattern, args.exclude_pattern)
    if args.max_files is not None:
        all_files = all_files[: args.max_files]

    overall = Counter()
    per_file = {}
    for i, src in enumerate(all_files, start=1):
        rel = src.relative_to(args.root_dir)
        dst = args.output_root / rel
        if args.skip_existing and dst.exists():
            print(f"[{i}/{len(all_files)}] {rel} (skip existing)")
            continue
        print(f"[{i}/{len(all_files)}] {rel}")
        try:
            stats = process_file(src, dst, cfg, matcher)
        except Exception as exc:
            print(f"ERROR while processing {rel}: {exc}")
            raise
        per_file[str(rel)] = dict(stats)
        overall.update(stats)

    summary = {
        "root_dir": str(args.root_dir),
        "output_root": str(args.output_root),
        "cache_path": str(args.cache_path),
        "files_processed": len(all_files),
        "bertscore_threshold": args.bertscore_threshold,
        "single_rouge_threshold": args.single_rouge_threshold,
        "multi_rouge_threshold": args.multi_rouge_threshold,
        "model_type": args.model_type,
        "overall_counts": dict(overall),
        "per_file": per_file,
    }
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary["overall_counts"], indent=2, sort_keys=True))
    print(f"Summary written to {args.summary_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-dir", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--output-root", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--cache-path", type=Path, default=CACHE_DEFAULT)
    ap.add_argument("--summary-path", type=Path, default=SUMMARY_DEFAULT)
    ap.add_argument("--pattern", type=str, default=None)
    ap.add_argument("--exclude-pattern", action="append", default=[])
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--model-type", type=str, default="distilroberta-base")
    ap.add_argument("--bertscore-threshold", type=float, default=0.93)
    ap.add_argument("--single-rouge-threshold", type=float, default=0.70)
    ap.add_argument("--multi-rouge-threshold", type=float, default=0.85)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--score-chunk-size", type=int, default=8192)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--rescale-with-baseline", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())
