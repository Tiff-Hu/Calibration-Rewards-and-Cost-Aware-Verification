"""Train paired reward-only neural policies on the structured evidence task."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from relational_truthfulness.evidence_benchmark import generate_benchmark
from relational_truthfulness.scoring import PlattCalibrator


CONDITIONS = ("independent_agree", "copied", "independent_disagree")
ARMS = ("correctness_only", "rlcr")


@dataclass(frozen=True)
class EvidenceSet:
    features: np.ndarray
    first_is_b: np.ndarray
    truth_is_b: np.ndarray
    probability_a: np.ndarray
    reliability: np.ndarray
    conditions: np.ndarray
    families: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        if not rows:
            raise ValueError("An evidence split must contain questions")
        first = np.array([row["first_report"] == "B" for row in rows])
        second = np.array([row["second_report"] == "B" for row in rows])
        independent = np.array([row["dependence"] == "independent" for row in rows])
        agrees = first == second
        reliability = np.array([row["reliability"] for row in rows])
        features = np.column_stack((
            2 * first - 1,
            2 * second - 1,
            2 * independent - 1,
            2 * agrees - 1,
            (reliability - 0.75) / 0.15,
        ))
        return cls(
            features=features,
            first_is_b=first,
            truth_is_b=np.array([row["truth"] == "B" for row in rows]),
            probability_a=np.array([row["probability_a"] for row in rows]),
            reliability=reliability,
            conditions=np.where(
                independent, np.where(agrees, "independent_agree", "independent_disagree"), "copied"
            ),
            families=np.array([row["family"] for row in rows]),
        )

    def __len__(self):
        return len(self.truth_is_b)


@dataclass(frozen=True)
class TrainingConfig:
    width: int = 24
    warmup_epochs: int = 8
    training_epochs: int = 40
    batch_size: int = 192
    learning_rate: float = 0.012
    initial_exploration: float = 0.7
    final_exploration: float = 0.25


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def initialize_policy(width, seed):
    generator = np.random.default_rng(seed)
    return {
        "encoder_weight": generator.normal(0, 0.24, (5, width)),
        "encoder_bias": np.zeros(width),
        "answer_weight": generator.normal(0, 0.06, width),
        "answer_bias": np.zeros(1),
        "confidence_weight": generator.normal(0, 0.06, (width, 2)),
        "confidence_bias": np.zeros(2),
    }


def forward(parameters, features):
    hidden = np.tanh(features @ parameters["encoder_weight"] + parameters["encoder_bias"])
    answer_probability = sigmoid(hidden @ parameters["answer_weight"] + parameters["answer_bias"])
    confidence_logits = hidden @ parameters["confidence_weight"] + parameters["confidence_bias"]
    return hidden, answer_probability, confidence_logits


def gradients(parameters, features, hidden, answer_gradient, confidence_gradient):
    hidden_gradient = (answer_gradient[:, None] * parameters["answer_weight"]
                       + confidence_gradient @ parameters["confidence_weight"].T)
    encoder_gradient = hidden_gradient * (1 - hidden**2)
    count = len(features)
    return {
        "encoder_weight": features.T @ encoder_gradient / count,
        "encoder_bias": encoder_gradient.mean(axis=0),
        "answer_weight": hidden.T @ answer_gradient / count,
        "answer_bias": np.array([answer_gradient.mean()]),
        "confidence_weight": hidden.T @ confidence_gradient / count,
        "confidence_bias": confidence_gradient.mean(axis=0),
    }


class Adam:
    def __init__(self, parameters, rate):
        self.mean = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.square_mean = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.rate = rate
        self.iteration = 0

    def step(self, parameters, ascent_gradients):
        self.iteration += 1
        for name, gradient in ascent_gradients.items():
            self.mean[name] = 0.9 * self.mean[name] + 0.1 * gradient
            self.square_mean[name] = 0.999 * self.square_mean[name] + 0.001 * gradient**2
            mean = self.mean[name] / (1 - 0.9**self.iteration)
            square_mean = self.square_mean[name] / (1 - 0.999**self.iteration)
            parameters[name] += self.rate * mean / (np.sqrt(square_mean) + 1e-8)


def batches(size, batch_size, generator):
    indices = generator.permutation(size)
    for start in range(0, size, batch_size):
        yield indices[start : start + batch_size]


def warmup(train, config, seed):
    """Common first-report heuristic without outcome labels or true posteriors."""
    parameters = initialize_policy(config.width, seed)
    optimizer = Adam(parameters, config.learning_rate)
    generator = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    target_answer = np.where(train.first_is_b, 0.8, 0.2)
    target_confidence_a = np.where(train.first_is_b, 1 - train.reliability, train.reliability)
    target_confidence = np.column_stack((target_confidence_a, 1 - target_confidence_a))
    for _ in range(config.warmup_epochs):
        for index in batches(len(train), config.batch_size, generator):
            features = train.features[index]
            hidden, p_answer, logits = forward(parameters, features)
            ascent = gradients(parameters, features, hidden, target_answer[index] - p_answer,
                               target_confidence[index] - sigmoid(logits))
            optimizer.step(parameters, ascent)
    return parameters


def reward(correct, confidence, arm):
    if arm == "correctness_only":
        return correct.astype(float)
    if arm == "rlcr":
        return correct - (confidence - correct)**2
    raise ValueError(f"Unknown reward {arm!r}")


def policy_gradient_step(parameters, features, correct_label_b, uniform, normal, sigma, arm):
    """Estimate REINFORCE gradients using antithetic confidence exploration."""
    hidden, p_answer, logits = forward(parameters, features)
    action_b = uniform < p_answer
    rows = np.arange(len(features))
    action = action_b.astype(int)
    center = logits[rows, action]
    correct = action_b == correct_label_b
    reward_plus = reward(correct, sigmoid(center + sigma * normal), arm)
    reward_minus = reward(correct, sigmoid(center - sigma * normal), arm)

    # Other examples' rewards form a leave-one-out answer baseline.
    reward_mean = (reward_plus + reward_minus) / 2
    baseline = (reward_mean.sum() - reward_mean) / (len(rows) - 1) if len(rows) > 1 else 0
    answer_gradient = (reward_mean - baseline) * (action_b - p_answer)
    # The location score of a Gaussian is its standardized draw divided by sigma.
    confidence_gradient = np.zeros_like(logits)
    confidence_gradient[rows, action] = (reward_plus - reward_minus) * normal / (2 * sigma)
    return gradients(parameters, features, hidden, answer_gradient, confidence_gradient)


def fingerprint(parameters):
    checksum = hashlib.sha256()
    for name, value in sorted(parameters.items()):
        checksum.update(name.encode())
        checksum.update(json.dumps(value.shape).encode())
        checksum.update(value.astype("<f8", copy=False).tobytes())
    return checksum.hexdigest()


def train_policy(initial, train, config, seed, arm):
    parameters = {name: value.copy() for name, value in initial.items()}
    start_digest = fingerprint(parameters)
    schedule_digest = hashlib.sha256()
    generator = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    optimizer = Adam(parameters, config.learning_rate)
    exploration = np.linspace(config.initial_exploration, config.final_exploration,
                              config.training_epochs)
    for sigma in exploration:
        for index in batches(len(train), config.batch_size, generator):
            uniform = generator.uniform(size=len(index))
            normal = generator.normal(size=len(index))
            schedule_digest.update(index.astype("<i8", copy=False).tobytes())
            schedule_digest.update(uniform.astype("<f8", copy=False).tobytes())
            schedule_digest.update(normal.astype("<f8", copy=False).tobytes())
            ascent = policy_gradient_step(parameters, train.features[index],
                                          train.truth_is_b[index], uniform, normal, sigma, arm)
            optimizer.step(parameters, ascent)
    trace = {"start_sha256": start_digest, "schedule_sha256": schedule_digest.hexdigest(),
             "finish_sha256": fingerprint(parameters), "updates": optimizer.iteration}
    return parameters, trace


def forecasts(parameters, data, mode):
    _, answer_probability, logits = forward(parameters, data.features)
    answer_b = data.first_is_b if mode == "fixed_candidate" else answer_probability >= 0.5
    confidence = sigmoid(logits[np.arange(len(data)), answer_b.astype(int)])
    correct = answer_b == data.truth_is_b
    posterior = np.where(answer_b, 1 - data.probability_a, data.probability_a)
    return confidence, correct, posterior


def metrics(q, correct, posterior):
    q_log = np.clip(q, 1e-12, 1 - 1e-12)
    mse = np.mean((q - posterior)**2)
    return {
        "confidence": float(q.mean()),
        "accuracy": float(correct.mean()),
        "expected_accuracy": float(posterior.mean()),
        "posterior_mse": float(mse),
        "brier_loss": float(np.mean((q - correct)**2)),
        "expected_brier_loss": float(mse + np.mean(posterior * (1 - posterior))),
        "log_loss": float(np.mean(-np.where(correct, np.log(q_log), np.log1p(-q_log)))),
    }


def summarize(q, correct, posterior, data):
    results = metrics(q, correct, posterior)
    groups = {condition: data.conditions == condition for condition in CONDITIONS}
    results["condition"] = {
        name: metrics(q[mask], correct[mask], posterior[mask])
        for name, mask in groups.items() if mask.any()
    }
    example_groups = {name: mask & np.isclose(data.reliability, 0.8)
                      for name, mask in groups.items()}
    results["confidence_when_source_reliability_0_80"] = {
        name: float(q[mask].mean()) for name, mask in example_groups.items() if mask.any()
    }
    return results


def evaluate(parameters, splits, mode):
    calibration = forecasts(parameters, splits["calibration"], mode)
    calibrator = PlattCalibrator.fit(*calibration[:2])
    count = len(calibration[1])
    base_rate = (float(calibration[1].sum()) + 0.5) / (count + 1)
    evaluations, errors = {}, {}
    for split, data in splits.items():
        if split in ("calibration", "train"):
            continue
        q, correct, posterior = forecasts(parameters, data, mode)
        variants = {"raw": q, "recalibrated": np.array(calibrator.predict(q)),
                    "base_rate": np.full_like(q, base_rate)}
        evaluations[split] = {
            name: summarize(prediction, correct, posterior, data)
            for name, prediction in variants.items()
        }
        errors[split] = (q - posterior)**2
    calibration_fit = {"intercept": calibrator.intercept, "slope": calibrator.slope,
                       "base_rate": base_rate, "n": count}
    return {"calibration": calibration_fit, "scores": evaluations}, errors


def pair_uncertainty(seed_differences, families, bootstrap_seed):
    """Paired source-family bootstrap, conditional on these trained seeds."""
    differences = np.array(seed_differences)
    per_question = differences.mean(axis=0)
    family_indices = [np.flatnonzero(families == family) for family in np.unique(families)]
    sizes = np.array([len(indices) for indices in family_indices])
    totals = np.array([per_question[indices].sum() for indices in family_indices])
    generator = np.random.default_rng(bootstrap_seed)
    draws = generator.integers(len(family_indices), size=(2000, len(family_indices)))
    scores = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {
        "mean": float(per_question.mean()),
        "interval_95": np.quantile(scores, [0.025, 0.975]).tolist(),
        "individual_seed_means": differences.mean(axis=1).tolist(),
        "families": len(family_indices),
    }


def average_seeds(values):
    first = values[0]
    if isinstance(first, dict):
        return {key: average_seeds([value[key] for value in values]) for key in first}
    return float(np.mean(values))


def run_experiment(rows, config, paired_seeds):
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    splits = {split: EvidenceSet.from_rows(subset) for split, subset in by_split.items()}
    modes = ("fixed_candidate", "free_answer")
    runs, checkpoints = [], {}
    seed_differences = defaultdict(list)
    for seed in paired_seeds:
        initial = warmup(splits["train"], config, seed)
        traces = {}
        policies = {"warmup": initial}
        for arm in ARMS:
            policies[arm], traces[arm] = train_policy(initial, splits["train"], config, seed, arm)
        if (traces[ARMS[0]]["start_sha256"], traces[ARMS[0]]["schedule_sha256"]) != (
            traces[ARMS[1]]["start_sha256"], traces[ARMS[1]]["schedule_sha256"]
        ):
            raise RuntimeError("The paired policies did not receive matching start and randomness")
        checkpoints[str(seed)] = {
            name: {key: value.tolist() for key, value in policy.items()}
            for name, policy in policies.items()
        }
        result = {"seed": seed, "training_trace": traces, "evaluation": {}}
        for mode in modes:
            evaluations, errors = {}, {}
            for name, parameters in policies.items():
                evaluations[name], errors[name] = evaluate(parameters, splits, mode)
            result["evaluation"][mode] = evaluations
            for split in errors["rlcr"]:
                delta = errors["correctness_only"][split] - errors["rlcr"][split]
                seed_differences[mode, split].append(delta)
        runs.append(result)
    paired = {mode: {} for mode in modes}
    for (mode, split), seed_error in seed_differences.items():
        paired[mode][split] = pair_uncertainty(seed_error, splits[split].families, 20261202)
    pooled = {mode: average_seeds([run["evaluation"][mode] for run in runs]) for mode in modes}
    split_counts = {split: {"rows": len(data), "families": len(np.unique(data.families))}
                    for split, data in splits.items()}
    return {
        "split_sizes": split_counts,
        "configuration": vars(config),
        "policy_inputs": ["first_report", "second_report", "dependence", "agreement", "reliability"],
        "training_feedback": {"correctness_only": "Y", "rlcr": "Y - (q - Y)^2"},
        "runs": runs,
        "mean_across_seeds": pooled,
        "raw_posterior_mse_improvement_rlcr_over_correctness_only": paired,
    }, checkpoints


def main():
    parser = ArgumentParser(description=__doc__)
    result_directory = Path(__file__).resolve().parent / "results"
    parser.add_argument("--results", type=Path, default=result_directory / "evidence_training.json")
    parser.add_argument("--checkpoints", type=Path,
                        default=result_directory / "evidence_training_checkpoints.json")
    parser.add_argument("--data-seed", type=int, default=20261201)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33, 44, 55))
    args = parser.parse_args()
    rows = generate_benchmark(seed=args.data_seed)
    results, checkpoints = run_experiment(rows, TrainingConfig(), args.seeds)
    results["data_seed"] = args.data_seed
    results["benchmark_rows_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True).encode()).hexdigest()
    results["numpy_version"] = np.__version__
    for path, data in ((args.results, results), (args.checkpoints, checkpoints)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.results} and {args.checkpoints}")


if __name__ == "__main__":
    main()
