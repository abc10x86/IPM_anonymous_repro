#!/usr/bin/env python3
"""
Rebuild QA CSV from pattern slice CSV using canonical templates in config/pattern_specs.json.

This script is useful to standardize QA generation from already extracted predicate slices
(without relying on many family-specific legacy scripts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote

import pandas as pd


def nice(uri: str) -> str:
    return unquote(str(uri).strip("<>").split("/resource/")[-1]).replace("_", " ")


def load_specs(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_template(tpl: str) -> str:
    return (
        str(tpl)
        .replace("{title}", "{query}")
        .replace("{author}", "{query}")
        .replace("“", '"')
        .replace("”", '"')
    )


def _pick_template(spec: dict, direction: str, predicate: str, n_answers: int) -> str:
    block = spec["templates"][direction]
    key = "singular" if n_answers == 1 else "plural"
    tpl = block[key].get(predicate)
    if tpl is None:
        # fallback to whichever exists
        tpl = block.get("plural", {}).get(predicate) or block.get("singular", {}).get(predicate)
    if tpl is None:
        raise KeyError(f"Template missing for {direction}/{predicate}")
    return _normalize_template(tpl)


def _get_card_col(df: pd.DataFrame) -> str:
    if "card_class" in df.columns:
        return "card_class"
    if "card_bin" in df.columns:
        return "card_bin"
    raise ValueError("Slices CSV must include either 'card_class' or 'card_bin'.")


def rebuild_qa(
    slices_csv: Path,
    family: str,
    direction: str,
    specs: dict,
    query_index_override: int | None = None,
) -> pd.DataFrame:
    if family not in specs:
        raise KeyError(f"Family '{family}' not found in specs.")
    if direction not in ("SOs", "SsO"):
        raise ValueError("direction must be SOs or SsO")

    spec = specs[family]
    query_idx = query_index_override
    if query_idx is None:
        query_idx = int(spec.get("pair_query_index_in_slices", {}).get(direction, 0))

    df = pd.read_csv(slices_csv)
    card_col = _get_card_col(df)

    # normalize required columns
    for col in ["pattern_id", "pred_local", "sup", "pr_quartile", "pairs"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {slices_csv}")

    rows: List[dict] = []

    for _, row in df.iterrows():
        pred = str(row["pred_local"])
        card = str(row[card_col])
        quart = str(row["pr_quartile"])
        pid = str(row["pattern_id"])
        sup = int(row["sup"]) if pd.notna(row["sup"]) else None

        pairs = json.loads(row["pairs"])

        query_to_answers: Dict[str, List[str]] = {}
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            q_uri = pair[query_idx]
            a_uri = pair[1 - query_idx]
            q_label = nice(q_uri)
            a_label = nice(a_uri)

            lst = query_to_answers.setdefault(q_label, [])
            if a_label not in lst:
                lst.append(a_label)

        for query, answers in query_to_answers.items():
            tpl = _pick_template(spec, direction, pred, len(answers))
            question = tpl.format(query=query)
            answer = ", ".join(answers)

            rows.append(
                {
                    "pattern_id": pid,
                    "predicate": pred,
                    "sup": sup,
                    "card_class": card,
                    "pr_quartile": quart,
                    "question": question,
                    "answer": answer,
                }
            )

    out = pd.DataFrame(rows)
    out = out.sort_values(["pattern_id", "predicate", "pr_quartile", "card_class", "question"]).reset_index(drop=True)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]

    ap = argparse.ArgumentParser(description="Rebuild QA CSV from slices + canonical templates")
    ap.add_argument("--slices-csv", type=Path, required=True)
    ap.add_argument("--family", type=str, required=True, help="Pattern family (e.g., Book_Writer)")
    ap.add_argument("--direction", type=str, choices=["SOs", "SsO"], required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--specs", type=Path, default=repo_root / "config" / "pattern_specs.json")
    ap.add_argument("--query-index", type=int, default=None, help="Override query side in pairs: 0 or 1")
    args = ap.parse_args()

    specs = load_specs(args.specs)
    qa = rebuild_qa(
        slices_csv=args.slices_csv,
        family=args.family,
        direction=args.direction,
        specs=specs,
        query_index_override=args.query_index,
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    qa.to_csv(args.out_csv, index=False)

    print(f"Rebuilt QA rows: {len(qa):,}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
