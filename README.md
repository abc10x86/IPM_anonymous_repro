# Frequency Helps, Structure Hurts: Diagnosing LLM Factual Recall Through Knowledge-Graph Schema Patterns

This repository contains the anonymized code and released model outputs for the study "Frequency Helps, Structure Hurts: Diagnosing LLM Factual Recall Through Knowledge-Graph Schema Patterns" on closed-book factual recall in large language models using schema-level question answering derived from a knowledge graph.

The current paper version uses a set-aware primary validation rule:

- `single`: exact or semantic entity match on the full answer
- `few`/`many`: one-to-one, order-invariant entity matching with full set recovery required for correctness
- `unsure`: abstention has precedence over correctness

The released raw model outputs are stored in `Result per pattern/`. The relabel step mirrors that directory into `Result per pattern PRIMARY_VALIDATED_BERTSET/` and appends the primary validation columns used in the paper.

## Repository contents

- `final_script.py`
  - Main inference/evaluation script used to prompt the LLMs and score raw outputs.
- `Result per pattern/`
  - Released per-pattern result files from the model runs.
- `analysis_out_entity_validation/bertscore_pair_cache_full.csv`
  - Precomputed pairwise BERTScore cache used by the primary relabeling step.
- `relabel_results_with_entity_set_validation.py`
  - Recomputes the paper's primary labels (`verdict_primary`, `primary_*`).
- `scripts/utils/build_cells.py`
  - Builds the grouped `cells.csv` table used by the cells-based analyses.
- `scripts/analysis/*.py`
  - Analysis scripts for the exploratory, controlled, and qualitative results.
- `config/pattern_specs.json`
  - Canonical schema-family templates, support values, and direction metadata.
- `scripts/qa/rebuild_qa_from_slices.py`
  - Rebuilds QA datasets from `*_by_bin_pr.csv` slices using canonical templates.
- `scripts/qa/prepare_zero_few_prompts.py`
  - Creates zero-shot and few-shot prompts from QA files.

## Environment

Use a Python environment with the dependencies in `requirements.txt`.

Example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`bert-score` requires `torch`; both are listed in `requirements.txt`.

## Main reproduction flow

### 1. Relabel the released raw outputs with the primary validator

This step is required for reproducing the current paper tables and figures.

```bash
python relabel_results_with_entity_set_validation.py \
  --root-dir "Result per pattern" \
  --output-root "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --cache-path "analysis_out_entity_validation/bertscore_pair_cache_full.csv" \
  --summary-json "analysis_out_entity_validation/relabel_summary.json"
```

### 2. Build grouped cells

```bash
python scripts/utils/build_cells.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --out-csv "outputs/analysis_out_decomposition_primary/cells.csv" \
  --label-mode primary
```

### 3. Run the core analyses

Exploratory outcomes:

```bash
python scripts/analysis/exploratory_outcomes_table.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --out-dir "outputs/analysis_out_exploratory" \
  --label-mode primary
```

Support decomposition:

```bash
python scripts/analysis/decomposition_exposure_incremental_analyses.py \
  --cells-csv "outputs/analysis_out_decomposition_primary/cells.csv" \
  --out-dir "outputs/analysis_out_decomposition_primary" \
  --label-mode primary \
  --fit-per-prompt
```

Directional asymmetry:

```bash
python scripts/analysis/directional_asymmetry_controlled_analysis.py \
  --cells-csv "outputs/analysis_out_decomposition_primary/cells.csv" \
  --out-dir "outputs/analysis_out_directional_asymmetry_primary"
```

Schema twins:

```bash
python scripts/analysis/schema_twins_predicate_learnability_analysis.py \
  --cells-csv "outputs/analysis_out_decomposition_primary/cells.csv" \
  --out-dir "outputs/analysis_out_schema_twins_primary"
```

Hallucination style:

```bash
python scripts/analysis/hallucination_style_by_structure_analysis.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --out-dir "outputs/analysis_out_hallucination_style" \
  --label-mode primary
```

Qualitative error analysis:

```bash
python scripts/analysis/error_quality_few_many_analysis.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --out-dir "outputs/analysis_out_error_quality" \
  --label-mode primary \
  --cards single,few,many
```

### 4. Optional diagnostics used for robustness or appendix-level analysis

BERTScore robustness check:

```bash
python bertscore_robustness_check.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --output-dir "outputs/analysis_out_bertscore_robustness"
```

Semantic closeness of non-correct outputs:

```bash
python scripts/analysis/semantic_closeness_noncorrect_analysis.py \
  --root-dir "Result per pattern PRIMARY_VALIDATED_BERTSET" \
  --cache-csv "analysis_out_entity_validation/bertscore_pair_cache_full.csv" \
  --out-dir "outputs/analysis_out_semantic_closeness_primary"
```

## Notes

- The released `Result per pattern/` files are the original scored model outputs.
- The primary relabel step does not rerun LLM inference; it only recomputes evaluation labels from the stored answers.
- Numerical differences at machine precision level do not affect the conclusions.
- Generated outputs under `outputs/` and `Result per pattern PRIMARY_VALIDATED_BERTSET/` are reproducible and are therefore not required to be versioned.
