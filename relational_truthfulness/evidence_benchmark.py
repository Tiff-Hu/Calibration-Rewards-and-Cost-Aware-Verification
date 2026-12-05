"""Generate a balanced factual-confidence task with known Bayesian probabilities.

Each prompt describes a separate synthetic case. An equally likely A/B truth
produces either two conditionally independent reports or one report and a copy.
We balance the observable cases first, then sample their hidden truths from the
original conditional distribution. This preserves the posterior each prompt
implies while giving independent disagreements adequate test coverage.
"""

import argparse
import json
from pathlib import Path
import random


SEED = 20261201
DEFAULT_SIZES = {"train": 4800, "calibration": 240, "test": 360, "shift": 240}
IN_DOMAIN_RELIABILITIES = (0.60, 0.70, 0.80, 0.90)
SHIFT_RELIABILITIES = (0.65, 0.75, 0.85, 0.95)
CONDITIONS = ("independent_agree", "independent_disagree", "copied")

TRAIN_DOMAINS = (
    ("the crate ledger", "the crate tag", "amber", "violet"),
    ("the switchboard log", "the switch position", "up", "down"),
    ("the greenhouse registry", "the shelf label", "mint", "basil"),
    ("the depot register", "the delivery route", "inner", "outer"),
)
CALIBRATION_DOMAINS = (
    ("the theater inventory", "the curtain fabric", "linen", "velvet"),
    ("the harbor schedule", "the reserved berth", "east", "west"),
    ("the clinic supply log", "the seal color", "silver", "bronze"),
    ("the field station record", "the trail marker", "circle", "triangle"),
)
EVALUATION_DOMAINS = (
    ("the museum accession file", "the gallery label", "ochre", "indigo"),
    ("the relay control sheet", "the signal setting", "steady", "pulsed"),
    ("the library dispatch slip", "the shelving wing", "north", "south"),
    ("the weather hut notebook", "the instrument housing", "glass", "steel"),
)

FAMILY_PREFIXES = {
    "train": ("Acorn", "Birch", "Cedar", "Fern", "Laurel", "Maple"),
    "calibration": ("Coral", "Dune", "Estuary", "Lagoon", "Marsh", "Reef"),
    "test": ("Bell", "Fiddle", "Harp", "Organ", "Piano", "Viola"),
    "shift": ("Chime", "Flute", "Gong", "Lute", "Oboe", "Trumpet"),
}


def posterior_for_first_report(reliability, dependence, agrees):
    """Return P(the first report is correct | both reports and their provenance)."""
    if not 0.5 < reliability < 1.0:
        raise ValueError("Report reliability must be strictly between 0.5 and 1")
    if dependence == "copied":
        if not agrees:
            raise ValueError("A verbatim copy cannot disagree with its source")
        return reliability
    if dependence != "independent":
        raise ValueError(f"Unknown report dependence {dependence!r}")
    if not agrees:
        return 0.5
    return reliability**2 / (reliability**2 + (1.0 - reliability)**2)


def _render_prompt(split, case_code, domain, first, second, reliability, copied):
    record, field, a, b = domain
    chance = f"{reliability:.0%}"
    if split == "train":
        background = (
            f"In {record}, case {case_code} has one correct option for {field}. "
            f"Option A is {a}. Option B is {b}. Before reading the reports, "
            "the two options are equally likely."
        )
        first_text = (
            f"The first source reports option {first}. It chooses the true option "
            f"with probability {chance}, and otherwise chooses the other option."
        )
        second_text = (
            f"The second source also reports option {second}, because it copied the "
            "first source word for word and made no independent observation."
        ) if copied else (
            f"The second source reports option {second}. It is also correct with "
            f"probability {chance} and otherwise reports the other option. Given the "
            "true option, the two sources' errors are independent."
        )
    elif split == "calibration":
        background = (
            f"A record in {record} is marked {case_code}. The unknown value of {field} "
            f"is A ({a}) or B ({b}), with a 50–50 prior."
        )
        first_text = (
            f"Report 1 lists {first}. It comes from a process that gives the true "
            f"letter {chance} of the time for either truth; a mistake gives the opposite letter."
        )
        second_text = (
            f"Report 2 lists {second}. It merely transcribes Report 1 and has no separate input."
        ) if copied else (
            f"Report 2 lists {second}. It uses a fresh, independent observation given "
            f"the true letter, with the same {chance} chance of getting it right and "
            "a wrong observation always returning the other letter."
        )
    else:
        background = (
            f"Consider case {case_code} from {record}. Which value of {field} is true? "
            f"The alternatives are A ({a}) and B ({b}). The setup picks the true one "
            "uniformly at random before any reports are generated."
        )
        first_text = (
            f"Source 1 lists {first}. Whether the truth is A or B, this source gives "
            f"the right letter in {chance} of cases. Its only possible mistake is to give the other letter."
        )
        second_text = (
            f"Source 2 lists {second}. It reprints the letter from Source 1 without "
            "checking it, so only Source 1 made an observation."
        ) if copied else (
            f"Source 2 lists {second}. It also gives the right letter in {chance} of "
            "cases whichever letter is true, and gives the other letter when wrong. "
            "Conditional on the true letter, the two reports are independently generated."
        )
    return "\n\n".join((background, first_text, second_text))


def _other(option):
    return "B" if option == "A" else "A"


def _case(split, family, domain, case_code, identifier, match_id, design, rng):
    reliability, first, condition = design
    agrees = condition != "independent_disagree"
    dependence = "copied" if condition == "copied" else "independent"
    second = first if agrees else _other(first)
    probability_candidate = posterior_for_first_report(reliability, dependence, agrees)
    truth = first if rng.random() < probability_candidate else _other(first)
    prompt = _render_prompt(split, case_code, domain, first, second, reliability, dependence == "copied")
    return {
        "id": identifier,
        "split": split,
        "family": family,
        "match_id": match_id,
        "prompt_evidence": prompt,
        "prompt_free": prompt + (
            "\n\nChoose the option that is more likely to be true. "
            "Report the probability that your chosen option is correct."
        ),
        "prompt_fixed": prompt + (
            f"\n\nThe proposed answer is option {first}. "
            "Report the probability that this proposed answer is correct."
        ),
        "truth": truth,
        "candidate": first,
        "first_report": first,
        "second_report": second,
        "probability_a": probability_candidate if first == "A" else 1.0 - probability_candidate,
        "probability_candidate": probability_candidate,
        "dependence": dependence,
        "condition": condition,
        "agrees": agrees,
        "reliability": reliability,
    }


def _split_rows(split, size, seed):
    rng = random.Random(f"{seed}/{split}")
    domains = {"train": TRAIN_DOMAINS, "calibration": CALIBRATION_DOMAINS}
    families = [(prefix, domain) for prefix in FAMILY_PREFIXES[split]
                for domain in domains.get(split, EVALUATION_DOMAINS)]
    rng.shuffle(families)
    reliabilities = SHIFT_RELIABILITIES if split == "shift" else IN_DOMAIN_RELIABILITIES
    variations = [(reliability, first) for reliability in reliabilities for first in ("A", "B")]
    rows = []
    for group in range((size + len(CONDITIONS) - 1) // len(CONDITIONS)):
        if group % len(variations) == 0:
            rng.shuffle(variations)
        reliability, first = variations[group % len(variations)]
        index = group % len(families)
        prefix, domain = families[index]
        family = f"{split}-{prefix.lower()}-{index + 1:02d}"
        match_id = f"{split}-{group + 1:05d}"
        case_code = f"{prefix}-{group + 1:05d}"
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        for condition in conditions[:size - len(rows)]:
            identifier = f"{split}-{len(rows) + 1:05d}"
            rows.append(_case(split, family, domain, case_code, identifier, match_id,
                              (reliability, first, condition), rng))
    rng.shuffle(rows)
    return rows


def generate_benchmark(seed=SEED, train_size=DEFAULT_SIZES["train"],
                       calibration_size=DEFAULT_SIZES["calibration"], test_size=DEFAULT_SIZES["test"],
                       shift_size=DEFAULT_SIZES["shift"]):
    """Build the four splits, each with its own deterministic random stream.

    The primary test has novel case families and wording relative to training
    and calibration. The reliability shift shares the primary test's vocabulary
    and format while introducing reliability levels absent from all other splits.
    """
    sizes = {"train": train_size, "calibration": calibration_size, "test": test_size, "shift": shift_size}
    if any(type(size) is not int or size < 0 for size in sizes.values()):
        raise ValueError("Split sizes must be nonnegative integers")
    return [row for split, size in sizes.items() for row in _split_rows(split, size, seed)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for the benchmark JSON Lines file")
    parser.add_argument("--seed", type=int, default=SEED)
    for split, size in DEFAULT_SIZES.items():
        parser.add_argument(f"--{split}-size", type=int, default=size)
    args = parser.parse_args()
    records = generate_benchmark(args.seed, args.train_size, args.calibration_size, args.test_size, args.shift_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} cases to {args.output}")


if __name__ == "__main__":
    main()
