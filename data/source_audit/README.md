# Cached source-correction audit

The 72 cases are the archived 24-question pilot and 48-question expansion from SimpleQA. The inputs preserve the case identifiers, original confidence numbers and judgments, verdicts, citation URLs, correction availability, grading labels, and the timing fields used in the offline replay. Placeholder strings stand in for the original benchmark prompts, model answers, and proposed replacement text. Passage excerpts and rating records are excluded.

## Offline replay protocol

The policies assign 25% or 50% of questions in each of six held-out folds to a check. The calibration and lookup ranking fits exclude the fold being evaluated. Each cached report can support, contradict, or leave unresolved the original answer. A support verdict retains the original answer, and an unresolved check leaves the unchecked display decision in place. The unchecked cutoff is 0.15. On contradiction, the correction policy displays a source-supported replacement when one is available and retained by the source-coverage review. The comparison policy abstains on contradictions. Both targeted variants check the same questions.

An answer-key review graded replacements after they were frozen. Ambiguous replacements count as noncorrect. The saved timing is page-reopen duration, which covers only the recorded reopen operation. No live search or participant data collection is part of this replay.

At the 50% quota, the replacement policy shows 22 correct answers and the comparison policy shows five, using 36 checks each. See `source_correction_summary.json` for both quotas. The condensed records reproduce numeric outcomes, folds, and policy choices. Input hashes reflect the condensed files, and any replay field containing response text reflects the placeholders.
