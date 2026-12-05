# Reproduction guide

Run the commands from the repository root unless the instructions say otherwise. The checked-in files under [results](../relational_truthfulness/results) are the reference outputs. Write new runs to `reproduced/`.

## Tier 1. Read the report and inspect the saved results

The [PDF](../report/calibration-rewards-and-cost-aware-verification.pdf) and its vector figures are included. [Data and provenance](../data/README.md) distinguishes archived factual grades, synthetic labels, and evaluation inputs.

| Exhibit | Saved input |
| --- | --- |
| Figure 1a · archived SimpleQA | [decision_value.json](../relational_truthfulness/results/decision_value.json) |
| Figure 1b and Table 1 · matched networks | [evidence_training.json](../relational_truthfulness/results/evidence_training.json) |
| Tables 1 and 4 · published 7B checkpoints | [evidence_published_evaluation.json](../relational_truthfulness/results/evidence_published_evaluation.json) |
| Figure 2a and Table 2 · fixed budget | [evidence_lookup.json](../relational_truthfulness/results/evidence_lookup.json) |
| Figures 2b–3 and Table 3 · prices and source reliability | [variable_lookup.json](../relational_truthfulness/results/variable_lookup.json) |

## Tier 2. Verify the recorded forecasts and factual replay

These steps use Python 3.12 and its standard library.

```bash
mkdir -p reproduced
python -m relational_truthfulness.reproduce_simpleqa \
  --input data/simpleqa_rlcr_confidence.csv \
  --output reproduced/simpleqa_recalibration.json

python -m relational_truthfulness.evidence_evaluation score \
  --benchmark relational_truthfulness/results/evidence_benchmark.jsonl \
  --predictions relational_truthfulness/results/evidence_published_correctness_predictions.jsonl \
                relational_truthfulness/results/evidence_published_rlcr_predictions.jsonl \
  --output reproduced/evidence_published_evaluation.json
```

The first command refits the log-loss curve and checks the recorded forecasts on the original 2,161-question holdout. The output includes the Brier and log losses and paired intervals. The second command rescores the saved outputs from the released 7B checkpoints using the original synthetic prompts and generation manifests.

The source-correction replay uses the packaged verdicts and grades from the 72-question factual audit.

```bash
audit=data/source_audit
python -m relational_truthfulness.verify_and_correct \
  --results-dir "$audit" \
  --revisions "$audit/verify_and_correct_revisions.json" \
  --replacement-grades "$audit/verify_and_correct_replacement_grades.json" \
  --source-audit "$audit/verify_and_correct_source_audit.json" \
  --timing "$audit/verify_and_correct_timing.json" \
  --plan "$audit/README.md" \
  --output reproduced/source_correction_replay.json
```

This reproduces the numerical replay, including the comparison of 5 versus 22 correct displays on the same 36 checks. The compact inputs retain the original review decisions and public citation URLs. Text placeholders stand in for the question and answer wording.

## Tier 3. Rerun matched training and the fixed-budget simulation

Use Python 3.12 and NumPy 2.3.5 in this environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-main.txt
mkdir -p reproduced
python -m unittest discover -s tests
python -m relational_truthfulness.evidence_training \
  --results reproduced/evidence_training.json \
  --checkpoints reproduced/evidence_training_checkpoints.json
python -m relational_truthfulness.evidence_lookup \
  --checkpoints reproduced/evidence_training_checkpoints.json \
  --output reproduced/evidence_lookup.json \
  --test-pool reproduced/evidence_lookup_test.jsonl
```

To run the lookup comparison on the archived checkpoint pairs, pass `--checkpoints relational_truthfulness/results/evidence_training_checkpoints.json`. The compact network retraining runs on CPU.

### How the simulations generate their cases

In the matched reward experiment, the generator balances independent agreement, independent disagreement, and copied agreement. It samples the hidden answer conditional on those observed reports. Binary grades drive training, and exact probabilities provide a separate evaluation target.

In the fixed-price lookup simulation, the generator draws A or B as the hidden truth with equal probability. Each independent source gives the true answer with its assigned reliability, so an 80%-reliable source gives the other answer 20% of the time. A copy repeats the first report. Policies see the initial report and source characteristics at allocation, then see the stored second report only for selected questions. Each policy buys ten checks per family across 60 families. The same draws underlie the displayed-answer counts, while expected payoff averages over outcomes under the simulator.

For the variable-price simulation, each workload contains all 64 combinations of four simulated reading-effort tiers, four initial reliabilities, and one to four optional sources. The price and reliability conditions share the underlying random draws. Offered average price and source reliability are matched across conditions. The 0.80-point budget applies to the whole workload. The reading-effort tiers and charges are assigned simulation inputs.

## Tier 4. Rerun the variable-price and sequential simulations

Use a separate Python 3.12 environment with NumPy 1.26.4, the runtime used to produce the archived results. Run this after deactivating any active environment.

```bash
python3.12 -m venv .venv-variable
source .venv-variable/bin/activate
python -m pip install -r reproduction/requirements-variable.txt
mkdir -p reproduced
python -m relational_truthfulness.variable_lookup \
  --checkpoints relational_truthfulness/results/evidence_training_checkpoints.json \
  --output reproduced/variable_lookup.json \
  --no-plots
```

The run includes the paired factorial experiment and the sequential follow-up. Add `--bundle-only` for the factorial comparison alone. To regenerate the standalone plots, install Matplotlib and omit `--no-plots`. Small numeric differences are possible when changing NumPy versions or numerical libraries.

## Build the paper and figures

With TeX Live and `latexmk` installed, compile from `report/`. Running `latexmk -pdf paper.tex` uses the included vector figures.

To regenerate the figures in a separate folder, install Matplotlib 3.9.2 and NumPy, then run this from the repository root.

```bash
python report/build_figures.py relational_truthfulness/results reproduced/figures
```

The figure script reads saved JSON summaries. The bundled [PDF](../report/calibration-rewards-and-cost-aware-verification.pdf) was compiled from the `paper.tex` in this repository.

## Optional fresh generation with the published checkpoints

The archived comparison uses the [correctness-only checkpoint](https://huggingface.co/mehuldamani/hotpot-v2-correctness-7b/tree/a53cf18a3dd01f78529d51ef8675727dec74785c) and the [RLCR checkpoint](https://huggingface.co/mehuldamani/hotpot-v2-brier-7b-no-split/tree/f8f97c3a773213d63f40ca4cec1a7f845e9631c6). The recorded MLX LM version and model hashes are in the prediction manifests. With the pinned model on disk and MLX LM installed, see `python -m relational_truthfulness.evidence_evaluation run --help` and use `--backend mlx --unconstrained --prefill-json --batch-size 24 --max-tokens 32`. Use the included benchmark for both checkpoints.
