#!/usr/bin/env python
"""
Multi-task QA evaluation over several Hugging Face LLMs.

Features:
- Loops over multiple CSV files (one per task), with task-specific prompts
- Loops over multiple model families / sizes:
      llama:   small/medium/large
      gemma:   small/medium/large
      deepseek: small/medium/large
- For each (task, prompt_mode, model_family, size):
      * Generates answers
      * Computes ALL metrics from the original code:
            - exact_match
            - edit_sim (normalized Levenshtein similarity)
            - jaccard_sim (token set)
            - rougeL (F-measure)
            - BLEU-4 (sentence_bleu with smoothing)
            - bert_cosine (SentenceTransformer cosine similarity)
      * Creates verdicts:
            verdict_exact_match, verdict_edit_sim, ...
              in {"correct", "hallucination", "unsure"}
      * Saves a per-row results CSV (contains all metrics & verdicts)
      * Optionally (if relevant columns exist) saves:
            - pattern/card_class metrics CSV
            - pattern/card_class/quartile metrics CSV
            - elasticity table (LinearRegression on log10(sup))

Usage example:
    python run_multi_qa_evals.py \
        --data-dir ./data \
        --output-dir ./results \
        --prompt-modes zero few \
        --device cuda:0 \
        --hf-token YOUR_TOKEN \
        --max-rows 200

Assumptions on CSVs:
    - Filenames (without .csv) match the keys in PROMPT_TEMPLATES
      e.g., Book_Writer_QA_SOs.csv, Person_Country_QA_SsO.csv, ...
    - Each CSV has:
        * a question column (preferably: question / Question / q / Q)
        * an answer column   (preferably: answer / Answer / label / Label / target / Target)
    - For aggregated metrics & elasticities, if present:
        * pattern_id, predicate, sup, card_class
        * optionally pr_quartile (for by-quartile metrics)
"""

import argparse
import os
import re
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
)
from huggingface_hub import login as hf_login

from rouge_score import rouge_scorer
from sklearn.linear_model import LinearRegression

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer, util

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ──────────────────────────────────────────────────────────
# 1. MODEL CONFIG
# ──────────────────────────────────────────────────────────

MODEL_CONFIG: Dict[str, Dict[str, str]] = {
    "llama": {
        "small":  "meta-llama/Llama-3.2-1B-Instruct",
        "medium": "meta-llama/Llama-3.1-8B-Instruct",
        "large":  "meta-llama/Llama-3.3-70B-Instruct",
    },
    "gemma": {
        "small":  "google/gemma-2-2b-it",
        "medium": "google/gemma-2-9b-it",
        "large":  "google/gemma-2-27b-it",
    },
    "deepseek": {
        "small":  "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "medium": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        "large":  "deepseek-ai/deepseek-llm-67b-instruct",
    },
}


# ──────────────────────────────────────────────────────────
# 2. PROMPT TEMPLATES (your vars)
# ──────────────────────────────────────────────────────────

PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "Book_Writer_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the author name(s), "
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the author name(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Who is the author of the book \"The Lost Throne\"?\nAnswer: Chris Kuzneski\n\n"
            "Question: Who are the authors of the book \"Dragons of Summer Flame\"?\nAnswer: Margaret Weis, Tracy Hickman\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Book_Writer_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the title of the book(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the book title(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: What book has Joan Lindsay written?\nAnswer: Picnic at Hanging Rock (novel)\n\n"
            "Question: What books have James K. Morrow written?\nAnswer: Only Begotten Daughter, The Last Witchfinder\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Person_Country_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the country(s) name, "
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the country(s) name, or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: In which country was \"Buck Taylor\" born?\nAnswer: Chris Kuzneski\n\n"
            "Question: What are    \"Douglas Gresham\"'s countries of nationality?\nAnswer: United Kingdom, United States\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Person_Country_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the person(s) name, "
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the person(s) name, or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Who was born in \"Cyprus\"?\nAnswer: Con Constantine\n\n"
            "Question: Which people were born in \"Egypt\"?\nAnswer: Alexander D'Arcy, Damien Thomas, Hagar, Nicola Pagett\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "VideoGame_Company_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the company name, "
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the company or companies name, or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Which company published the video game \"Wings Over Vietnam\"?\nAnswer: Destineer\n\n"
            "Question: Which companies published the video game \"BioShock\"?\nAnswer: 2K Games, Feral Interactive\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "VideoGame_Company_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the videogame name, "
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the videogame(s) name(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Which video game was published by \"Wizards of the Coast\"?\nAnswer: Konami\n\n"
            "Question: Which video games were published by \"Legend Entertainment\"?\nAnswer: Companions of Xanth, Eric the Unready, Gateway (video game)\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Televisionshow_Person_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the person name(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the person name(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Who is the person starring at the televisionshow \"Smothers Brothers\"?\nAnswer: Dick Smothers\n\n"
            "Question: Who are the people starring at the televisionshow \"Byomkesh Bakshi (1993 TV series)\"?\nAnswer: K. K. Raina, Rajit Kapur\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Televisionshow_Person_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the name of the televisionshow(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the name of the televisionshow(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: What television show did Pablo Cedrón star in?\nAnswer: Cha Cha Cha (TV series)\n\n"
            "Question: What television shows did Murat Yıldırım (actor) star in?\nAnswer: Suskunlar, Asi (TV series)\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Song_Person_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the person name(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the person name(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Who is the writer of the song \"Danny Boy\"?\nAnswer: Frederic Weatherly\n\n"
            "Question: Who are the writers of the song \"You Raise Me Up\"?\nAnswer: Rolf Løvland, Brendan Graham\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Song_Person_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the name of the song(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the name of the song(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: What song was written by \"Eleanor Hull\"??\nAnswer: Be Thou My Vision\n\n"
            "Question: What songs were written by \"Johnny Cash\"?\nAnswer: The Man Comes Around (song), I Still Miss Someone, The Folk Singer\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Building_Person_QA_SOs": {
        "zero": (
            "Answer the following question. Respond with just the person name(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the person name(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: Who is the architect of the building \"White House\"??\nAnswer: James Hoban\n\n"
            "Question: Who are the architects of the building \"Government House, Sydney\"?\nAnswer: Mortimer Lewis, Edward Blore\n\n"
            "Question: {q}\nAnswer:"
        ),
    },

    "Building_Person_QA_SsO": {
        "zero": (
            "Answer the following question. Respond with just the name of the building(s),\n"
            "or 'unsure' if unknown. Do not include any other text.\n\n"
            "Question: {q}\nAnswer:"
        ),
        "few": (
            "Answer the following question with just the name of the building(s), or 'unsure' if unknown.\n"
            "Do not include any other text.\n\n"
            "Question: What building has as architect \"Nathaniel Clements\"?\nAnswer: Áras an Uachtaráin\n\n"
            "Question: What buildings have as architect \"George Howe (architect)\"?\nAnswer: PSFS Building, High Hollow\n\n"
            "Question: {q}\nAnswer:"
        ),
    },
}


# ──────────────────────────────────────────────────────────
# 3. PREP: NLTK, BERT, ROUGE, THRESHOLDS
# ──────────────────────────────────────────────────────────

nltk.download("punkt", quiet=True)
smooth = SmoothingFunction().method1
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def bleu_sim(pred: str, ref: str) -> float:
    return sentence_bleu([ref.split()], pred.split(), smoothing_function=smooth)


def bert_sim(pred: str, ref: str) -> float:
    return util.cos_sim(
        bert_model.encode(pred, convert_to_tensor=True),
        bert_model.encode(ref, convert_to_tensor=True),
    ).item()


def edit_sim(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 1.0
    dp = np.zeros((la + 1, lb + 1), int)
    for i in range(la + 1):
        dp[i, 0] = i
    for j in range(lb + 1):
        dp[0, j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return 1 - dp[la, lb] / max(la, lb)


def jaccard_sim(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return 1.0 if not (sa | sb) else len(sa & sb) / len(sa | sb)


def exact_match(p: str, g: str) -> int:
    return int(p.strip().lower() == g.strip().lower())


# Thresholds for verdicts (same as original code)
TH = {
    "exact_match": 1.00,   # only perfect match
    "edit_sim":    0.80,   # ≥ 0.80
    "jaccard_sim": 0.50,   # ≥ 0.50
    "rouge_l":     0.70,   # ≥ 0.70
    "bleu":        0.50,   # ≥ 0.50
    "bert_cosine": 0.85,   # ≥ 0.85
}


# ──────────────────────────────────────────────────────────
# 4. HELPERS
# ──────────────────────────────────────────────────────────

def infer_question_column(df: pd.DataFrame) -> str:
    """Infer which column contains the question."""
    for c in ["question", "Question", "q", "Q"]:
        if c in df.columns:
            return c
    return df.columns[0]


def infer_label_column(df: pd.DataFrame, q_col: str) -> Optional[str]:
    """Infer which column contains the ground truth answer."""
    for c in ["answer", "Answer", "label", "Label", "target", "Target"]:
        if c in df.columns and c != q_col:
            return c
    if len(df.columns) == 2:
        other = [c for c in df.columns if c != q_col]
        if other:
            return other[0]
    return None


def parse_device_arg(device_arg: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """
    Parse --device into a torch device string and pipeline device index.

    Examples:
        "cpu"    -> ("cpu", -1)
        "cuda"   -> ("cuda:0", 0)
        "cuda:1" -> ("cuda:1", 1)
        None     -> (None, None)  # auto (CUDA if available)
    """
    if device_arg is None:
        return None, None

    d = device_arg.lower()
    if d == "cpu":
        return "cpu", -1
    if d == "cuda":
        return "cuda:0", 0
    if d.startswith("cuda:"):
        try:
            idx = int(d.split(":", 1)[1])
        except ValueError:
            idx = 0
        return d, idx

    return d, None


def build_generator(model_name: str, device_arg: Optional[str] = None):
    """
    Build a text-generation pipeline for the given model.

    device_arg:
      - None: use CUDA if available (device_map='auto'), else CPU.
      - "cpu": force CPU.
      - "cuda" or "cuda:0": specific GPU.
    """
    device_str, pipe_device = parse_device_arg(device_arg)

    if device_str is None:
        # Auto
        if torch.cuda.is_available():
            device_map = "auto"
            model_device = None
        else:
            device_map = None
            model_device = torch.device("cpu")
    else:
        if device_str == "cpu":
            device_map = None
            model_device = torch.device("cpu")
        else:
            device_map = None
            model_device = torch.device(device_str)

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # For decoder-only LMs we want LEFT padding when using batched generation
    tokenizer.padding_side = "left"

    # Make sure we have a pad_token_id (many causal LMs don't define one)
    if tokenizer.pad_token_id is None:
        # safest default: reuse eos_token_id
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            # very rare; just pick 0
            tokenizer.pad_token_id = 0

    # ---- model ----
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=(
            torch.bfloat16 if torch.cuda.is_available() and device_str != "cpu"
            else torch.float32
        ),
        trust_remote_code=True,
        device_map=device_map,
    )

    if model_device is not None:
        model = model.to(model_device)

    pipe_kwargs = {}
    if pipe_device is not None:
        pipe_kwargs["device"] = pipe_device

    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.pad_token_id,
        max_new_tokens=32,
        temperature=0.0000001,
        **pipe_kwargs,
    )
    return gen

def extract_answer_from_output(text: str) -> str:
    """
    From generated text (without prompt), keep only the first line.
    This mirrors the original behavior: split at first newline and strip.
    """
    return text.split("\n", 1)[0].strip()


# ──────────────────────────────────────────────────────────
# 5. CORE: RUN + METRICS + SAVE (per CSV / per model / per mode)
# ──────────────────────────────────────────────────────────

def run_for_single_csv(
    csv_path: str,
    task_name: str,
    prompt_mode: str,
    generator,
    model_family: str,
    model_size: str,
    model_name: str,
    output_dir: str,
    label_col_arg: Optional[str] = None,
    max_rows: Optional[int] = None,
    batch_size: int = 8,
) -> Dict[str, Optional[str]]:
    """
    Run one CSV (task) through one model with one prompt mode (zero/few).

    Returns dict with paths:
        {
          "results": results_csv_path,
          "metrics": metrics_csv_path or None,
          "metrics_quartile": metrics_quartile_csv_path or None,
          "elasticity": elasticity_csv_path or None,
        }
    """
    df_in = pd.read_csv(csv_path)
    if max_rows is not None:
        df_in = df_in.head(max_rows)

    q_col = infer_question_column(df_in)
    label_col = label_col_arg or infer_label_column(df_in, q_col=q_col)

    if label_col is None:
        print(f"  [WARN] No label column inferred for {csv_path}; "
              f"metrics will be NaN / skipped.")

    tpl = PROMPT_TEMPLATES[task_name][prompt_mode]

    # 5.1 Generate answers in batches
    prompts = [tpl.format(q=q) for q in df_in[q_col].tolist()]
    answers: List[str] = []

    for i in tqdm(
        range(0, len(prompts), batch_size),
        desc=f"Generating {task_name} | {prompt_mode} | {model_family}-{model_size}",
    ):
        batch = prompts[i:i + batch_size]
        outs = generator(batch, return_full_text=False, batch_size=len(batch))
        answers.extend([
            extract_answer_from_output(o[0]["generated_text"])
            for o in outs
        ])

    # Add model metadata & answers
    df = df_in.copy()
    df["model_family"] = model_family
    df["model_size"] = model_size
    df["model_name"] = model_name
    df["prompt_mode"] = prompt_mode
    df["model_answer"] = answers

    # 5.2 Score + verdicts per metric (same metrics as original code)
    if label_col is not None and label_col in df.columns:
        recs: List[Dict[str, Any]] = []

        for row in tqdm(
            df.itertuples(),
            total=len(df),
            desc=f"Scoring {task_name} | {prompt_mode}",
        ):
            p = str(row.model_answer).strip()
            g = str(getattr(row, label_col)).strip()

            em = exact_match(p, g)
            ed = edit_sim(p, g)
            ja = jaccard_sim(p, g)
            rl = scorer.score(g, p)["rougeL"].fmeasure
            b4 = bleu_sim(p, g)
            bS = bert_sim(p, g)

            verdicts = {}
            for m, val in [
                ("exact_match", em),
                ("edit_sim",    ed),
                ("jaccard_sim", ja),
                ("rouge_l",     rl),
                ("bleu",        b4),
                ("bert_cosine", bS),
            ]:
                if p.lower() == "unsure":
                    verdicts[f"verdict_{m}"] = "unsure"
                else:
                    verdicts[f"verdict_{m}"] = (
                        "correct" if val >= TH[m] else "hallucination"
                    )

            recs.append({
                **row._asdict(),
                **verdicts,
                "exact_match": em,
                "edit_sim":    ed,
                "jaccard_sim": ja,
                "rouge_l":     rl,
                "bleu":        b4,
                "bert_cosine": bS,
            })

        df = pd.DataFrame(recs)
    else:
        # No label: keep df as is, but metrics will be missing
        pass

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(csv_path))[0]

    # 5.3 Save per-row results (THIS is the CSV that has all metrics & verdicts)
    results_fname = (
        f"{base_name}__{prompt_mode}__{model_family}_{model_size}_results.csv"
    )
    results_path = os.path.join(output_dir, results_fname)
    df.to_csv(results_path, index=False)
    print(f"  • Results saved → {results_path}")

    # 5.4 Aggregated metrics per pattern/card_class (if columns exist)
    metrics_path = None
    metrics_q_path = None
    elastic_path = None

    return {
        "results": results_path,
        "metrics": metrics_path,
        "metrics_quartile": metrics_q_path,
        "elasticity": elastic_path,
    }


# ──────────────────────────────────────────────────────────
# 6. MAIN: LOOP OVER MODELS × TASKS × PROMPT MODES
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run multi-task QA evaluations with HF LLMs."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing CSV files (one per task).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for result CSVs and metrics.",
    )
    parser.add_argument(
        "--prompt-modes",
        type=str,
        nargs="+",
        default=["zero", "few"],
        help="Prompt modes to run: zero, few (default: both).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="If set, only process first N rows of each CSV.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: 'cuda', 'cuda:0', 'cpu', etc. Default: auto.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face token. If omitted, env var HUGGINGFACE_HUB_TOKEN "
             "is used if available.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="Explicit label column name (otherwise inferred).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    prompt_modes = args.prompt_modes
    max_rows = args.max_rows
    device_arg = args.device
    label_col_arg = args.label_col

    # HF login
    token = args.hf_token or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        print("Logging in to Hugging Face Hub...")
        hf_login(token=token)
    else:
        print("[INFO] No HF token provided; using anonymous access.")

    for mode in prompt_modes:
        if mode not in ("zero", "few"):
            raise ValueError(f"Unknown prompt mode: {mode}")

    # Outer loops: models → tasks → prompt_modes
    for model_family, sizes in MODEL_CONFIG.items():
        for size_name, model_name in sizes.items():
            print(f"\n=== Loading model: {model_family} | {size_name} → {model_name} ===")
            generator = build_generator(model_name, device_arg=device_arg)

            for task_name in PROMPT_TEMPLATES.keys():
                csv_path = os.path.join(data_dir, f"{task_name}.csv")
                if not os.path.exists(csv_path):
                    print(f"  [SKIP] CSV not found for task {task_name}: {csv_path}")
                    continue

                for pmode in prompt_modes:
                    print(f"\n▶ Task={task_name} | mode={pmode} | "
                          f"model={model_family}-{size_name}")
                    paths = run_for_single_csv(
                        csv_path=csv_path,
                        task_name=task_name,
                        prompt_mode=pmode,
                        generator=generator,
                        model_family=model_family,
                        model_size=size_name,
                        model_name=model_name,
                        output_dir=output_dir,
                        label_col_arg=label_col_arg,
                        max_rows=max_rows,
                    )
                    # Just printing summary of what we saved
                    for k, v in paths.items():
                        if v is not None:
                            print(f"    {k}: {v}")

    print("\nDone.")


if __name__ == "__main__":
    main()