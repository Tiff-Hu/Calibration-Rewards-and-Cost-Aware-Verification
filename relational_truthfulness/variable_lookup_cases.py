"""Paired synthetic lookup workloads with independently varied price and quality."""

from dataclasses import dataclass
from itertools import product

import numpy as np


COST_TICK = 0.005
FLAT_COST = 10
MAX_SOURCES = 4
READING_WORDS = (50, 150, 400, 800)
FIRST_RELIABILITIES = (0.55, 0.70, 0.78, 0.90)
QUOTE_CENTERS = (7, 9, 11, 13)
MEAN_SOURCE_RELIABILITY = 0.78
NARROW_OFFSETS = (-0.04, -0.02, 0.02, 0.04)
WIDE_OFFSETS = (-0.16, -0.08, 0.08, 0.16)
COST_JITTER = 3
QUALITY_SIGNAL_SD = 0.06


@dataclass(frozen=True)
class Workload:
    """A 64-case workload with public quotes and hidden realized outcomes.

    The case vectors have one entry per factorial cell. Other arrays have
    one column per possible source; only values marked active are offered.
    Allocators may see the tier, active mask, quotes, maximum costs, and
    quality signals. Actual costs, true reliabilities, truths, and votes are
    simulator records. A truth or vote of True supports the first answer.
    """

    tier: np.ndarray
    first_p: np.ndarray
    active: np.ndarray
    quote: np.ndarray
    actual_cost: np.ndarray
    max_cost: np.ndarray
    true_reliability: np.ndarray
    quality_signal: np.ndarray
    truth: np.ndarray
    votes: np.ndarray

    def __len__(self):
        return len(self.tier)


def generate_workload(seed: int, variable_price: bool, wide_quality: bool) -> Workload:
    """Use one cell at each combination of tier, first reliability, and count.

    Workloads with the same seed reuse all latent draws. Quoted costs average
    10 ticks in either price condition, and offered reliabilities average .78
    in either quality condition. Both means are matched in each workload.
    Reading levels are simulated effort proxies with assigned prices.
    """
    rng = np.random.default_rng(seed)
    cells = list(product(range(len(READING_WORDS)), FIRST_RELIABILITIES,
                         range(1, MAX_SOURCES + 1)))
    tier = np.array([cell[0] for cell in cells], dtype=int)
    first_p = np.array([cell[1] for cell in cells])
    source_count = np.array([cell[2] for cell in cells])
    active = np.arange(MAX_SOURCES) < source_count[:, None]

    variable_quotes = np.zeros(active.shape, dtype=int)
    quality_levels = np.zeros(active.shape, dtype=int)
    first_offer = np.arange(MAX_SOURCES)[None, :] == 0
    for index, center in enumerate(QUOTE_CENTERS):
        in_tier = active & (tier[:, None] == index)
        # Balance the first offer on its own for the preliminary one-source replay.
        for offered in (in_tier & first_offer, in_tier & ~first_offer):
            count = int(offered.sum())
            residual = rng.integers(-COST_JITTER, COST_JITTER + 1, size=count // 2)
            variable_quotes[offered] = center + rng.permutation(
                np.concatenate((residual, -residual))
            )
            quality_levels[offered] = rng.permutation(np.tile(np.arange(4), count // 4))

    quote = variable_quotes if variable_price else np.where(active, FLAT_COST, 0)
    cost_noise = rng.integers(-COST_JITTER, COST_JITTER + 1, size=active.shape)
    actual_cost = np.where(active, quote + cost_noise, 0)
    max_cost = np.where(active, quote + COST_JITTER, 0)
    offsets = np.array(WIDE_OFFSETS if wide_quality else NARROW_OFFSETS)
    true_reliability = np.where(active, MEAN_SOURCE_RELIABILITY + offsets[quality_levels],
                                MEAN_SOURCE_RELIABILITY)
    signal_noise = rng.normal(0, QUALITY_SIGNAL_SD, size=active.shape)
    quality_signal = np.where(active, np.clip(true_reliability + signal_noise, 0.52, 0.97),
                              MEAN_SOURCE_RELIABILITY)

    truth = rng.random(len(cells)) < first_p
    source_correct = rng.random(active.shape) < true_reliability
    votes = active & (source_correct == truth[:, None])

    # Pair the same tie-breaking order across policies and regimes. Rotate that
    # order across workloads so an earlier factorial cell does not win every tie.
    order = rng.permutation(len(cells))
    arrays = tuple(values[order] for values in (
        tier, first_p, active, quote, actual_cost, max_cost, true_reliability,
        quality_signal, truth, votes,
    ))
    for array in arrays:
        array.setflags(write=False)
    return Workload(*arrays)
