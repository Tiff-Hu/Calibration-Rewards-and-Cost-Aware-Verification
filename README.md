# Calibration Rewards and Cost-Aware Verification in Factual Question Answering

Tiffany Hu · STATS 211 final project · UCLA · December 2026

This project studies how an assistant can improve its confidence forecasts and use a limited budget to select source checks. It combines post-hoc calibration on archived SimpleQA answers, a matched training experiment that isolates a Brier-based reward, and simulations of verification under fixed and variable prices.

[Read the report](report/calibration-rewards-and-cost-aware-verification.pdf) · [Reproduce the results](reproduction/README.md) · [Data and provenance](data/README.md)

| Study | Main result |
| --- | --- |
| SimpleQA recalibration | Held-out Brier loss fell from 0.2437 to 0.1063. A constant base-rate forecast scored 0.1072. |
| Matched reward training | Adding the Brier penalty reduced squared probability error from 0.0654 to 0.0042 across five pairs of compact networks on simulated cases with known source relationships. |
| Published 7B checkpoints | On fresh simulated cases, probability error was 0.0272 for the correctness-only checkpoint and 0.0164 for the RLCR checkpoint. |
| Fixed-budget verification | Expected-payoff ranking gained 0.0439 modeled points per question over confidence ranking at the same 600-check budget. |
| Variable-price verification | Widening the range of source reliability increased the realized advantage of expected-payoff ranking by 0.0684 points per question. The price contrast was −0.0114 with a 95% interval that included zero. |

The allocation experiments use binary simulated questions, specified source characteristics, and assigned payoffs and prices. The public-source audit shows how source evidence can support a correction on factual questions. Payoff points measure the experimental objective.

## Repository layout

```text
report/
  calibration-rewards-and-cost-aware-verification.pdf
  paper.tex, methods.tex
  figures/                         Vector figures used in the report
  build_figures.py                  Rebuilds the report figures from saved results
relational_truthfulness/
  *.py                              Experiment code and scoring rules
  results/                          Saved results, synthetic cases, and predictions
data/
  simpleqa_rlcr_confidence.csv        Confidence values and archived grades
  source_audit/                     Derived source-audit replay inputs
reproduction/
  README.md                         Commands and runtime requirements
tests/                              Unit tests for the packaged experiments
```

## Run the tests

Use Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-main.txt
python -m unittest discover -s tests
```
