# Data and provenance

## Archived SimpleQA confidence

[The confidence CSV](simpleqa_rlcr_confidence.csv) contains the calibration or evaluation split, raw confidence, and binary archived judge grade for 4,321 public benchmark candidates. The grade represents judge acceptance. Here the fitted curve and baseline use the 2,160 calibration records. Reported scores use the 2,161 evaluation records.

The source join matched exact question text, reference answers, and metadata across the two pinned releases before excluding five few-shot items. The split used seed `2026`. The CSV preserves record order within each split for paired bootstrap reproduction. Its SHA-256 is `ee14d15fe4eb98e9b1841362f19fba86c5a886a5655fb621672198e3b6dfa936`.

- [SimpleQA release at d785eed](https://huggingface.co/datasets/OpenEvals/SimpleQA/tree/d785eed336ea739b1c01683a6edc977a47e4cb8b)
- [Damani et al. Hotpot-trained SimpleQA outputs at be2624b](https://github.com/damanimehul/RLCR/tree/be2624b1753d738b9552df4dd6d50ac33b3668ee/eval_outputs/Hotpot-models/simpleqa)

## Public-source correction audit

[The compact audit inputs](source_audit/README.md) include source verdicts, archived and reference grades, replacement grades, and citation URLs. They support numerical replay of the original candidate-withholding and source-correction rules on 72 SimpleQA cases. The [saved summary](source_audit/source_correction_summary.json) records the factual outcomes. Use the citation URLs to inspect the original evidence.

## Published model checkpoints

The checkpoint releases are linked at the exact revisions used for fresh generation. [Correctness-only checkpoint](https://huggingface.co/mehuldamani/hotpot-v2-correctness-7b/tree/a53cf18a3dd01f78529d51ef8675727dec74785c) · [RLCR checkpoint](https://huggingface.co/mehuldamani/hotpot-v2-brier-7b-no-split/tree/f8f97c3a773213d63f40ca4cec1a7f845e9631c6)

## Project files named in the report

| Material | Files |
| --- | --- |
| Synthetic case generators | [Confidence benchmark](../relational_truthfulness/evidence_benchmark.py), [fixed-budget cases](../relational_truthfulness/evidence_lookup_cases.py), [variable-price workloads](../relational_truthfulness/variable_lookup_cases.py) |
| Locally trained compact networks | [Matched checkpoints](../relational_truthfulness/results/evidence_training_checkpoints.json), [training results](../relational_truthfulness/results/evidence_training.json) |
| Held-out cases | [Synthetic confidence benchmark](../relational_truthfulness/results/evidence_benchmark.jsonl), [fixed-budget test cases](../relational_truthfulness/results/evidence_lookup_test.jsonl) |
| Held-out predictions from the released models | [Correctness-only predictions](../relational_truthfulness/results/evidence_published_correctness_predictions.jsonl), [RLCR predictions](../relational_truthfulness/results/evidence_published_rlcr_predictions.jsonl), [scored comparison](../relational_truthfulness/results/evidence_published_evaluation.json) |
| Fixed- and variable-budget outputs | [evidence_lookup.json](../relational_truthfulness/results/evidence_lookup.json), [variable_lookup.json](../relational_truthfulness/results/variable_lookup.json) |
| Manuscript and figures | [LaTeX source](../report/paper.tex), [Methods](../report/methods.tex), [figure PDFs](../report/figures), [figure generation script](../report/build_figures.py) |
| Reproduction | [Commands and version requirements](../reproduction/README.md) |

The prediction manifests record the checkpoint revisions, decoding parameters, and file checksums. The linked upstream projects provide their own terms and attribution information.
