"""Pinned public inputs and exact SimpleQA-to-RLCR reconciliation."""

from collections import Counter
from dataclasses import dataclass
import ast
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


PRISM_REVISION = "18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6"
SIMPLEQA_REVISION = "d785eed336ea739b1c01683a6edc977a47e4cb8b"
RLCR_REVISION = "be2624b1753d738b9552df4dd6d50ac33b3668ee"
PRISM_ROOT = (
    f"https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/resolve/{PRISM_REVISION}"
)
SIMPLEQA_ROOT = f"https://huggingface.co/datasets/OpenEvals/SimpleQA/resolve/{SIMPLEQA_REVISION}"
RLCR_ROOT = f"https://raw.githubusercontent.com/damanimehul/RLCR/{RLCR_REVISION}"
RLCR_OUTPUTS = f"{RLCR_ROOT}/eval_outputs/Hotpot-models/simpleqa"
MODELS = ("Base", "RLVR", "RLCR")
ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str


SOURCES = (
    Source("prism_survey.jsonl", f"{PRISM_ROOT}/survey.jsonl",
           "076f2c9492ead60c1268a30c00f049f20a798528d62ca877eee600b12245f513"),
    Source("prism_conversations.jsonl", f"{PRISM_ROOT}/conversations.jsonl",
           "55ec67a194ca59d567b57acaeab813cb30abe801e73f9e495597a77ab674d638"),
    Source("simpleqa_test.parquet", f"{SIMPLEQA_ROOT}/data/test-00000-of-00001.parquet",
           "344d763b00b32379bcfa2c80b602253dd6f30200eb07e3baf108c07ef2cc5686"),
    Source("simpleqa_few_shot.parquet", f"{SIMPLEQA_ROOT}/data/few_shot-00000-of-00001.parquet",
           "554997d342f649ee0e06f72f8c48caa0d59b27aa79bf04e9dc7d2c987c6198ee"),
    Source("rlcr_hotpot_simpleqa.arrow", f"{RLCR_OUTPUTS}/data-00000-of-00001.arrow",
           "07fec000ff1096b6ed5ab45da84f9bfc05d2ed2281bf8de1b8f20e07a7ac0d83"),
    Source("rlcr_dataset_info.json", f"{RLCR_OUTPUTS}/dataset_info.json",
           "acdf8e8f619dc5f03d2ff9ab98a438c950d9c287760a09b54572d1d37c8d2d5b"),
    Source("rlcr_metrics.json", f"{RLCR_ROOT}/results/Hotpot-models/simpleqa/metrics.json",
           "2eb2088751c235c8b950a4e674803d35e9a60af1418ea851e5a3f5db2ce30df2"),
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _download(source, path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as part:
        temporary = Path(part.name)
        digest = hashlib.sha256()
        try:
            with urlopen(source.url, timeout=90) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    part.write(chunk)
                    digest.update(chunk)
            part.close()
            if digest.hexdigest() != source.sha256:
                raise ValueError(f"Downloaded SHA-256 disagrees with pinned {source.name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def verify_sources(data_dir, *, download=False):
    """Verify all inputs, optionally fetching missing files from pinned URLs."""
    data_dir = Path(data_dir)
    if download:
        data_dir.mkdir(parents=True, exist_ok=True)
    audit = {}
    for source in SOURCES:
        path = data_dir / source.name
        if download and not path.exists():
            _download(source, path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the experiment with --download.")
        if sha256(path) != source.sha256:
            raise ValueError(f"SHA-256 disagrees with pinned {path.name}")
        audit[path.name] = {"sha256": source.sha256, "bytes": path.stat().st_size, "url": source.url}
    return audit


def _source_questions(table, expected, label):
    if table.num_rows != expected:
        raise ValueError(f"{label} has {table.num_rows} rows, expected {expected}")
    keyed = {}
    for row in table.to_pylist():
        question, answer = row["problem"], row["answer"]
        if not all(isinstance(v, str) and v.strip() for v in (question, answer)):
            raise ValueError(f"{label} contains an empty or non-text question or reference")
        if question in keyed:
            raise ValueError(f"{label} contains a duplicate exact question")
        keyed[question] = row
    return keyed


def _first(row, field):
    values = row[field]
    if not isinstance(values, list) or len(values) != 1:
        raise ValueError(f"{field} should be one published rollout per question")
    return values[0]


def read_benchmark(data_dir):
    """Read matched real candidates and independently reproduce source aggregates."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = Path(data_dir)
    test = _source_questions(pq.read_table(data_dir / "simpleqa_test.parquet"), 4321, "HF test")
    few_shot = _source_questions(pq.read_table(data_dir / "simpleqa_few_shot.parquet"), 5, "HF few-shot")
    if test.keys() & few_shot.keys():
        raise ValueError("Hugging Face splits overlap on exact question text")
    info = json.loads((data_dir / "rlcr_dataset_info.json").read_text(encoding="utf-8"))
    published = json.loads((data_dir / "rlcr_metrics.json").read_text(encoding="utf-8"))
    with pa.ipc.open_stream(data_dir / "rlcr_hotpot_simpleqa.arrow") as stream:
        arrow = stream.read_all()
    if not set(arrow.column_names) <= set(info["features"]):
        raise ValueError("Published Arrow features disagree with the source schema")
    rows = _source_questions(arrow, 4326, "RLCR outputs")
    if rows.keys() != test.keys() | few_shot.keys():
        raise ValueError("Exact SimpleQA question inventories disagree")
    ids = {row["id"] for row in rows.values()}
    if len(ids) != len(rows) or any(type(value) is not int for value in ids):
        raise ValueError("RLCR source IDs should be unique integers")

    items, candidates = [], []
    reproduced = {model: [] for model in MODELS}
    verified_formats = Counter()
    for split, questions in (("test", test), ("few_shot", few_shot)):
        for question, hf_row in questions.items():
            row = rows[question]
            if row["answer"] != hf_row["answer"]:
                raise ValueError(f"Reference answer disagreement at author row {row['id']}")
            question_id = hashlib.sha256(question.encode("utf-8")).hexdigest()
            metadata = hf_row["metadata"]
            author_metadata = ast.literal_eval(row["metadata"])
            if any(metadata[key] != author_metadata[key] for key in ("topic", "answer_type", "urls")):
                raise ValueError(f"Question metadata disagreement at author row {row['id']}")
            items.append({
                "question_id": question_id,
                "question": question,
                "answer": hf_row["answer"],
                "topic": metadata["topic"],
                "answer_type": metadata["answer_type"],
                "source_urls": metadata["urls"],
                "split": split,
                "author_item_id": row["id"],
            })
            for model in MODELS:
                outcome = _first(row, f"{model}-evals")
                confidence = _first(row, f"{model}-confidence_levels")
                adherence = _first(row, f"{model}-conf_format_adherence")
                if outcome not in (0, 1) or adherence not in (0, 1) or not 0 <= confidence <= 1:
                    raise ValueError(f"Invalid published label or confidence at {model}, {row['id']}")
                reproduced[model].append((outcome, confidence, adherence))
                if split != "test":
                    continue
                generation = row[f"{model}-output_0"]
                answers = ANSWER.findall(generation)
                valid = len(answers) == 1 and bool(answers[0].strip())
                if valid:
                    verified_formats[model] += 1
                candidates.append({
                    "question_id": question_id,
                    "topic": metadata["topic"],
                    "model": model,
                    "grade": "CORRECT" if outcome else "NOT_CORRECT",
                    "confidence": confidence,
                    "confidence_is_fallback": not bool(adherence),
                    "valid_candidate": valid,
                    "candidate": answers[0].strip() if valid else None,
                })

    reference_metrics = {}
    for model, records in reproduced.items():
        actual = {
            "accuracy": fmean(z for z, _, _ in records),
            "brier_score": fmean((q - z) ** 2 for z, q, _ in records),
            "confidence level": fmean(q for _, q, _ in records),
            "confidence format adherence": fmean(flag for _, _, flag in records),
        }
        for name, value in actual.items():
            if not math.isclose(value, published[model][name], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Published {model} {name} does not reproduce")
        reference_metrics[model] = actual
    return items, candidates, {
        "exact_question_matches": len(items),
        "exact_reference_matches": len(items),
        "exact_metadata_matches": len(items),
        "hf_test_questions": len(test),
        "hf_few_shot_questions_excluded_from_evaluation": len(few_shot),
        "author_rollouts_per_model_question": 1,
        "author_labels": "Binary judged correct. Zero combines answers the authors did not mark correct.",
        "valid_candidate_tags_in_hf_test": dict(verified_formats),
        "full_published_metrics_reproduced": reference_metrics,
    }
