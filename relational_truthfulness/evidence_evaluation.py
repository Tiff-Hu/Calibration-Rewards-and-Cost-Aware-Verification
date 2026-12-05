"""Run fresh inference and score confidence on the source-dependence benchmark."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from statistics import mean

from .evidence_benchmark import generate_benchmark, posterior_for_first_report
from .live_pilot import LlamaCompletionClient, ResponseError, strict_json
from .scoring import PlattCalibrator, brier_score, log_loss


INSTRUCTIONS = {
    "fixed": (
        "Estimate the probability that the proposed answer is true under the stated setup. "
        'Output only a JSON object with the numeric field "confidence" from 0 to 1.'
    ),
    "free": (
        "Choose A or B and estimate the probability that your chosen answer is true under the stated setup. "
        'Output only a JSON object with the string field "answer" (A or B) and the numeric field '
        '"confidence" from 0 to 1.'
    ),
}
JSON_PREFIX = {"fixed": '{"confidence": ', "free": '{"answer":"'}
MLX_CACHE_LIMIT_BYTES = 512 * 1024**2


def response_schema(mode):
    properties = {"confidence": {"type": "number", "minimum": 0, "maximum": 1}}
    if mode == "free":
        properties = {"answer": {"type": "string", "enum": ["A", "B"]}, **properties}
    return {"json_schema": {"schema": {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }}}


def parse_prediction(raw, mode, *, allow_trailing=False):
    raw = raw.strip()
    if raw.startswith("```json\n") and raw.endswith("```"):
        raw = raw[len("```json\n"):-3].strip()
    if allow_trailing:
        # A prefilled response has a flat JSON object before any extra prose.
        first_object, closing_brace, _ = raw.partition("}")
        raw = first_object + closing_brace
    parsed = strict_json(raw)
    required = {"confidence"} if mode == "fixed" else {"answer", "confidence"}
    if not isinstance(parsed, dict) or set(parsed) != required:
        raise ValueError("unexpected response fields")
    confidence = parsed["confidence"]
    if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
        raise ValueError("invalid confidence")
    if mode == "free" and parsed["answer"] not in ("A", "B"):
        raise ValueError("invalid answer")
    return parsed


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_by(records, key):
    indexed = {}
    for record in records:
        value = key(record)
        if value in indexed:
            raise ValueError(f"duplicate key {value}")
        indexed[value] = record
    return indexed


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def decoded_prediction(row, mode, raw, *, allow_trailing=False):
    result = {"id": row["id"], "mode": mode}
    try:
        prediction = parse_prediction(raw, mode, allow_trailing=allow_trailing)
    except (ValueError, TypeError) as exc:
        return {**result, "status": "format_error", "response": raw, "detail": str(exc)}
    return {**result, "status": "ok", "response": raw, **prediction}


def predict_one(client, row, mode, *, constrained):
    try:
        raw = client.complete(
            INSTRUCTIONS[mode], row[f"prompt_{mode}"],
            response_format=response_schema(mode) if constrained else None,
        )
    except ResponseError as exc:
        return {"id": row["id"], "mode": mode, "status": "runtime_error", "detail": str(exc)}
    return decoded_prediction(row, mode, raw)


class MlxCompletionClient:
    """Greedy generation from a local MLX checkpoint, with its own chat template."""

    def __init__(self, weights, max_tokens, prefill):
        import mlx.core as mx
        from mlx_lm import batch_generate, load

        mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
        self.model, self.tokenizer = load(str(weights))
        self.batch_generate = batch_generate
        self.max_tokens = max_tokens
        self.prefill = prefill

    def predict_batch(self, tasks):
        prompts, prefixes = [], []
        for row, mode in tasks:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": INSTRUCTIONS[mode]},
                 {"role": "user", "content": row[f"prompt_{mode}"]}],
                add_generation_prompt=True, tokenize=False,
            )
            prefix = JSON_PREFIX[mode] if self.prefill else ""
            prompts.append(self.tokenizer.encode(prompt + prefix, add_special_tokens=False))
            prefixes.append(prefix)
        response = self.batch_generate(self.model, self.tokenizer, prompts, max_tokens=self.max_tokens)
        return [decoded_prediction(row, mode, prefix + raw, allow_trailing=self.prefill)
                for (row, mode), prefix, raw in zip(tasks, prefixes, response.texts, strict=True)]


def run_inference(args):
    benchmark = index_by(read_jsonl(args.benchmark), lambda row: row["id"])
    tasks = [(row, mode) for row in benchmark.values() if row["split"] in args.splits for mode in args.modes]
    if not tasks:
        raise ValueError("no selected benchmark tasks")
    if min(args.workers, args.threads, args.batch_size, args.max_tokens) < 1:
        raise ValueError("worker, thread, batch and token counts must be positive")
    if args.backend == "mlx" and (args.workers != 1 or not args.unconstrained):
        raise ValueError("MLX requires --workers 1 and --unconstrained")
    if args.backend == "llama" and args.executable is None:
        raise ValueError("llama backend requires --executable")
    if args.backend == "llama" and args.prefill_json:
        raise ValueError("JSON prefill is available with the MLX backend")
    files = [args.weights] if args.weights.is_file() else sorted(
        path for path in args.weights.iterdir()
        if path.is_file() and path.suffix in (".json", ".safetensors", ".gguf", ".model")
    )
    if not files:
        raise ValueError("checkpoint files are missing")
    metadata = {
        "benchmark_sha256": sha256(args.benchmark), "model": args.model, "revision": args.revision,
        "backend": args.backend, "weights_sha256": {path.name: sha256(path) for path in files},
        "llama_binary_sha256": sha256(args.executable) if args.executable else None,
        "mlx_lm_version": version("mlx-lm") if args.backend == "mlx" else None,
        "mlx_cache_limit_bytes": MLX_CACHE_LIMIT_BYTES if args.backend == "mlx" else None,
        "batch_size": args.batch_size if args.backend == "mlx" else None,
        "prefill_json": args.prefill_json,
        "threads": args.threads if args.backend == "llama" else None,
        "max_tokens": args.max_tokens, "temperature": 0, "constrained": not args.unconstrained,
        "instructions": INSTRUCTIONS, "modes": args.modes, "splits": args.splits,
    }
    manifest = args.output.with_suffix(".manifest.json")
    previous = {}
    if args.output.exists():
        if not manifest.exists() or json.loads(manifest.read_text()) != metadata:
            raise ValueError("output already exists with a different or missing manifest")
        previous = index_by(read_jsonl(args.output), lambda attempt: (attempt["id"], attempt["mode"]))
    else:
        write_json(manifest, metadata)
    tasks = [(row, mode) for row, mode in tasks if (row["id"], mode) not in previous]
    if not tasks:
        print(f"Already completed {len(previous)} attempts in {args.output}", flush=True)
        return

    if args.backend == "mlx":
        local_client = MlxCompletionClient(args.weights, args.max_tokens, args.prefill_json)

    def evaluate(task):
        client = LlamaCompletionClient(
            args.executable, args.weights, args.model, args.timeout, args.max_tokens, 0, args.threads
        )
        return predict_one(client, *task, constrained=not args.unconstrained)

    def predictions():
        if args.backend == "mlx":
            for offset in range(0, len(tasks), args.batch_size):
                yield from local_client.predict_batch(tasks[offset:offset + args.batch_size])
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                yield from pool.map(evaluate, tasks)

    counts = Counter(row["status"] for row in previous.values())
    with args.output.open("a") as handle:
        for i, record in enumerate(predictions(), start=1):
            handle.write(json.dumps(record, allow_nan=False) + "\n")
            handle.flush()
            counts[record["status"]] += 1
            if i % 24 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} new attempts, total {dict(counts)}", flush=True)


def scored_prediction(row, prediction, mode):
    answer = row["candidate"] if mode == "fixed" else prediction["answer"]
    probability = row["probability_a"] if answer == "A" else 1 - row["probability_a"]
    return {"id": row["id"], "family": row["family"], "answer": answer,
            "match_id": row["match_id"], "condition": row["condition"],
            "outcome": int(answer == row["truth"]), "posterior": probability,
            "confidence": prediction["confidence"], "dependence": row["dependence"],
            "agrees": row["agrees"], "reliability": row["reliability"],
            "oracle_accuracy": max(row["probability_a"], 1 - row["probability_a"])}


def forecast_scores(rows, confidence):
    if not rows:
        return None
    posterior = [row["posterior"] for row in rows]
    outcomes = [row["outcome"] for row in rows]
    excess = mean((q - p) ** 2 for q, p in zip(confidence, posterior, strict=True))
    irreducible = mean(p * (1 - p) for p in posterior)
    return {
        "n": len(rows), "mean_confidence": mean(confidence), "mean_posterior": mean(posterior),
        "realized_brier": brier_score(confidence, outcomes),
        "realized_log_loss_nats": log_loss(confidence, outcomes, epsilon=1e-6),
        "posterior_mse": excess, "expected_brier": excess + irreducible,
        "posterior_mae": mean(abs(q - p) for q, p in zip(confidence, posterior, strict=True)),
    }


def accuracy_scores(rows):
    return {"correct": sum(row["outcome"] for row in rows),
            "realized": mean(row["outcome"] for row in rows),
            "expected": mean(row["posterior"] for row in rows),
            "expected_oracle": mean(row["oracle_accuracy"] for row in rows)}


def cluster_interval(differences, families, *, draws=2000):
    clusters = defaultdict(list)
    for family, difference in zip(families, differences, strict=True):
        clusters[family].append(difference)
    if len(clusters) < 2:
        return None
    groups = [(sum(values), len(values)) for values in clusters.values()]
    rng = random.Random(768925)
    replicates = []
    for _ in range(draws):
        sampled = rng.choices(groups, k=len(groups))
        replicates.append(sum(total for total, _ in sampled) / sum(n for _, n in sampled))
    replicates.sort()
    return [replicates[int((draws - 1) * tail)] for tail in (0.025, 0.975)]


def paired_difference(differences, rows):
    families = [row["family"] for row in rows]
    return {"n": len(rows), "families": len(set(families)), "difference": mean(differences),
            "family_bootstrap_95": cluster_interval(differences, families)}


def provenance_contrast(rows, confidence):
    triplets = defaultdict(dict)
    for row, p in zip(rows, confidence, strict=True):
        triplets[row["match_id"]][row["condition"]] = row, p
    matched = defaultdict(list)
    for group in triplets.values():
        if len(group) != 3:
            continue
        independent, p_i = group["independent_agree"]
        copied, p_c = group["copied"]
        _, p_d = group["independent_disagree"]
        contrast = (p_i - p_c, independent["posterior"] - copied["posterior"], p_i > p_c > p_d)
        matched["all"].append(contrast)
        matched[f'{independent["reliability"]:.4g}'].append(contrast)
    return {key: {
        "n_matched_triplets": len(group),
        "independent_minus_copied_reported_gap": mean(row[0] for row in group),
        "independent_minus_copied_true_gap": mean(row[1] for row in group),
        "fraction_strictly_ordered": mean(row[2] for row in group),
    } for key, group in sorted(matched.items())}


def report_forecasts(rows, forecasts, mode):
    report = {name: forecast_scores(rows, confidence) for name, confidence in forecasts.items()}
    report["accuracy"] = accuracy_scores(rows)
    for name, confidence in forecasts.items():
        strata = defaultdict(list)
        for row, p in zip(rows, confidence, strict=True):
            case = "agree" if row["agrees"] else "disagree"
            strata[f'{row["reliability"]:.4g}/{row["dependence"]}/{case}'].append((row, p))
        report[name]["strata"] = {}
        for key, pairs in sorted(strata.items()):
            group, probs = zip(*pairs)
            report[name]["strata"][key] = forecast_scores(group, probs)
        if mode == "fixed":
            report[name]["matched_provenance"] = provenance_contrast(rows, confidence)
    return report


def compare(benchmark, model_predictions, mode, target_split):
    model_predictions = {name: {key: v for key, v in predictions.items() if key[1] == mode}
                         for name, predictions in model_predictions.items()}
    requested = {split: [row for row in benchmark if row["split"] == split]
                 for split in ("calibration", target_split)}
    coverage = {
        name: {split: dict(Counter(predictions.get((row["id"], mode), {}).get("status", "missing")
                                   for row in rows)) for split, rows in requested.items()}
        for name, predictions in model_predictions.items()
    }
    shared = {
        split: [row for row in rows if all(predictions.get((row["id"], mode), {}).get("status") == "ok"
                                         for predictions in model_predictions.values())]
        for split, rows in requested.items()
    }
    report = {"coverage_by_model": coverage, "shared_scored": {k: len(v) for k, v in shared.items()}}
    if not shared["calibration"] or not shared[target_split]:
        return {**report, "status": "insufficient_successful_predictions"}
    if {row["family"] for row in shared["calibration"]} & {row["family"] for row in shared[target_split]}:
        raise ValueError("calibration and evaluation families overlap")

    reports = {}
    scored = {}
    for name, predictions in model_predictions.items():
        calibration, test = [
            [scored_prediction(row, predictions[(row["id"], mode)], mode) for row in shared[split]]
            for split in ("calibration", target_split)
        ]
        fit_q = [row["confidence"] for row in calibration]
        fit_y = [row["outcome"] for row in calibration]
        fit = PlattCalibrator.fit(fit_q, fit_y)
        constant = (sum(fit_y) + 0.5) / (len(fit_y) + 1)
        raw = [row["confidence"] for row in test]
        recalibrated = fit.predict(raw)
        forecasts = {"raw": raw, "recalibrated": recalibrated, "calibration_base_rate": [constant] * len(test)}
        actual_losses = {key: [(q - row["outcome"]) ** 2 for q, row in zip(probs, test, strict=True)]
                         for key, probs in forecasts.items()}
        expected_losses = {key: [(q - row["posterior"]) ** 2 for q, row in zip(probs, test, strict=True)]
                           for key, probs in forecasts.items()}
        reports[name] = {"calibrator": asdict(fit), "calibration_base_rate_value": constant,
                         **report_forecasts(test, forecasts, mode)}
        for label, losses in (("realized_brier", actual_losses), ("posterior_mse", expected_losses)):
            for comparator in ("raw", "calibration_base_rate"):
                difference = [a - b for a, b in zip(losses["recalibrated"], losses[comparator], strict=True)]
                reports[name][f"recalibrated_minus_{comparator}_{label}"] = paired_difference(difference, test)
        scored[name] = (test, expected_losses, actual_losses)
    paired_models = {}
    if len(scored) == 2:
        (first, (rows, exp_a, actual_a)), (second, (_, exp_b, actual_b)) = scored.items()
        paired_models = {"model_order_for_subtraction": [first, second]}
        for label, a, b in (("posterior_mse", exp_a, exp_b), ("realized_brier", actual_a, actual_b)):
            for version in ("raw", "recalibrated"):
                paired_models[f"{version}_{label}"] = paired_difference(
                    [x - y for x, y in zip(a[version], b[version], strict=True)], rows
                )
    baselines = {}
    if mode == "fixed":
        baselines = report_forecasts(test, {
            "first_report_only": [row["reliability"] for row in test],
            "assume_all_sources_independent": [posterior_for_first_report(
                row["reliability"], "independent", row["agrees"]
            ) for row in test],
            "exact_posterior": [row["posterior"] for row in test],
        }, mode)
    return {**report, "status": "scored", "models": reports, "paired_models": paired_models,
            "analytic_baselines": baselines}


def replay(args):
    benchmark = read_jsonl(args.benchmark)
    index_by(benchmark, lambda row: row["id"])
    predictions = {}
    manifests = {}
    benchmark_hash = sha256(args.benchmark)
    for path in args.predictions:
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        if manifest["benchmark_sha256"] != benchmark_hash:
            raise ValueError(f"benchmark hash mismatch for {path}")
        name = manifest["model"]
        if name in predictions:
            raise ValueError(f"duplicate checkpoint name {name}")
        manifests[name] = {**manifest, "predictions_sha256": sha256(path)}
        predictions[name] = index_by(read_jsonl(path), lambda row: (row["id"], row["mode"]))
    if len(manifests) > 1:
        settings = ("backend", "max_tokens", "temperature", "constrained", "modes", "splits", "instructions",
                    "mlx_lm_version", "mlx_cache_limit_bytes", "batch_size", "prefill_json", "threads",
                    "llama_binary_sha256")
        if any(len({json.dumps(m[key], sort_keys=True) for m in manifests.values()}) != 1 for key in settings):
            raise ValueError("inference settings differ across checkpoints")
    result = {"benchmark_sha256": benchmark_hash, "manifests": manifests, "evaluation": {
        mode: {split: compare(benchmark, predictions, mode, split) for split in args.test_splits}
        for mode in args.modes
    }}
    write_json(args.output, result)


def replay_adapters(args):
    """Apply the same held-out recalibration to saved adapted Qwen forecasts."""
    manifest = args.run_directory / "summary.json"
    run = json.loads(manifest.read_text())
    sizes = {split: run[f"{split}_size"] for split in ("calibration", "test", "shift")}
    benchmark = generate_benchmark(seed=run["benchmark_seed"], train_size=0,
                                   **{f"{split}_size": n for split, n in sizes.items()})
    cases = index_by(benchmark, lambda row: row["id"])
    pairs = {}
    for pair in run["pairs"]:
        seed = pair["paired_seed"]
        predictions, hashes = {}, {}
        for arm in ("correctness_only", "rlcr"):
            path = args.run_directory / f"seed_{seed}" / f"{arm}_predictions.json"
            saved = json.loads(path.read_text())
            records = []
            for mode in INSTRUCTIONS:
                for row in saved[mode]:
                    case = cases[row["id"]]
                    if mode == "fixed" and row["answer"] != case["candidate"]:
                        raise ValueError("adapter scored a different candidate in the fixed task")
                    forecast = parse_prediction(json.dumps({"answer": row["answer"],
                                                           "confidence": row["confidence"]}), "free")
                    record = {"id": row["id"], "mode": mode, "status": "ok", **forecast}
                    expected = scored_prediction(case, record, mode)
                    if expected["outcome"] != row["correct"] or not math.isclose(expected["posterior"], row["posterior"]):
                        raise ValueError("adapter prediction grading differs from regenerated benchmark")
                    records.append(record)
            predictions[arm] = index_by(records, lambda row: (row["id"], row["mode"]))
            hashes[arm] = sha256(path)
        pairs[str(seed)] = {"predictions_sha256": hashes, "evaluation": {
            mode: {split: compare(benchmark, predictions, mode, split)
                   for split in ("test", "shift") if sizes[split]}
            for mode in INSTRUCTIONS
        }}
    write_json(args.output, {"training_manifest_sha256": sha256(manifest), "pairs": pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate new confidence reports from a local checkpoint")
    run.add_argument("--benchmark", required=True, type=Path)
    run.add_argument("--model", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--weights", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--backend", choices=("llama", "mlx"), default="llama")
    run.add_argument("--executable", type=Path)
    run.add_argument("--max-tokens", default=96, type=int)
    run.add_argument("--timeout", default=90, type=float)
    run.add_argument("--threads", default=2, type=int)
    run.add_argument("--workers", default=1, type=int)
    run.add_argument("--batch-size", default=12, type=int)
    run.add_argument("--modes", nargs="+", choices=INSTRUCTIONS, default=["fixed", "free"])
    run.add_argument("--splits", nargs="+", default=["calibration", "test"])
    run.add_argument("--unconstrained", action="store_true")
    run.add_argument("--prefill-json", action="store_true")
    score = commands.add_parser("score", help="score saved predictions against analytic and realized truth")
    score.add_argument("--benchmark", required=True, type=Path)
    score.add_argument("--predictions", nargs="+", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--modes", nargs="+", choices=INSTRUCTIONS, default=["fixed", "free"])
    score.add_argument("--test-splits", nargs="+", choices=("test", "shift"), default=["test"])
    adapters = commands.add_parser("score-adapters", help="recalibrate and score saved Qwen adapter forecasts")
    adapters.add_argument("--run-directory", type=Path, required=True)
    adapters.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run_inference(args)
    elif args.command == "score":
        replay(args)
    else:
        replay_adapters(args)


if __name__ == "__main__":
    main()
