"""Corpus-level BLEU and METEOR with paired bootstrap intervals.

This is the method of Supplementary Tables S14, S16 and S17:

- BLEU-1 to BLEU-4 and METEOR are corpus scores of pycocoevalcap. The statistics of each report (BLEU n-gram counts and
  lengths, METEOR 1.5 statistics) are summed over the reports and the score is computed from the sums. ROUGE-L is the
  mean of the per-report scores (the pycocoevalcap corpus ROUGE-L).
- The 95% interval resamples the reports with replacement (10,000 times, seed 42) and recomputes the corpus scores for
  every resample; all rows of one dataset use the same resamples (paired). The reported "±" is half the width of the
  2.5th-97.5th percentile interval.

The corpus scores computed from the sums are checked against pycocoevalcap's own ``compute_score`` for every row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

METRICS = ("BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L")
# METEOR 1.5 parameters for the default language ("en"), as used by pycocoevalcap
METEOR_ALPHA, METEOR_BETA, METEOR_GAMMA, METEOR_DELTA = 0.85, 0.20, 0.60, 0.75
METEOR_WEIGHTS = (1.0, 0.6, 0.8, 0.6)


def bleu_statistics(pairs: list[tuple[str, str, str]]) -> np.ndarray:
    """Per-report BLEU statistics: test length, closest reference length, guessed and correct n-grams (n = 1..4)."""
    from pycocoevalcap.bleu.bleu_scorer import BleuScorer

    scorer = BleuScorer(n=4)
    for _, reference, prediction in pairs:
        scorer += (prediction, [reference])
    rows = []
    for c in scorer.ctest:
        reflen = min((abs(length - c["testlen"]), length) for length in c["reflen"])[1]
        rows.append([c["testlen"], reflen] + list(c["guess"]) + list(c["correct"]))
    return np.asarray(rows, dtype=float)


def bleu_from_sums(sums: np.ndarray) -> np.ndarray:
    """BLEU-1..4 from summed statistics (pycocoevalcap ``compute_score`` with option "closest")."""
    tiny, small = 1e-15, 1e-9
    scores, product = [], 1.0
    for k in range(4):
        product = product * (sums[..., 6 + k] + tiny) / (sums[..., 2 + k] + small)
        scores.append(product ** (1.0 / (k + 1)))
    scores = np.stack(scores, -1)
    ratio = (sums[..., 0] + tiny) / (sums[..., 1] + small)
    brevity = np.where(ratio < 1, np.exp(1 - 1 / np.minimum(ratio, 1)), 1.0)
    return scores * brevity[..., None]


def meteor_statistics(meteor: Any, pairs: list[tuple[str, str, str]]) -> np.ndarray:
    """Per-report METEOR 1.5 statistics. A report whose words all match in one chunk has no fragmentation penalty,
    so its chunk count is summed as 0, as in the METEOR 1.5 Java implementation."""
    stats = np.asarray([[float(x) for x in meteor._stat(prediction, [reference]).split()]
                        for _, reference, prediction in pairs], dtype=float)
    perfect = (stats[:, 21] == stats[:, 0]) & (stats[:, 22] == stats[:, 1]) & (stats[:, 20] == 1)
    stats[perfect, 20] = 0
    return stats


def meteor_from_sums(sums: np.ndarray) -> np.ndarray:
    test_len, ref_len, test_func, ref_func = sums[..., 0], sums[..., 1], sums[..., 2], sums[..., 3]
    test_w = sum(METEOR_WEIGHTS[i] * (METEOR_DELTA * sums[..., 4 + 4 * i] + (1 - METEOR_DELTA) * sums[..., 6 + 4 * i])
                 for i in range(4))
    ref_w = sum(METEOR_WEIGHTS[i] * (METEOR_DELTA * sums[..., 5 + 4 * i] + (1 - METEOR_DELTA) * sums[..., 7 + 4 * i])
                for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = test_w / (METEOR_DELTA * (test_len - test_func) + (1 - METEOR_DELTA) * test_func)
        recall = ref_w / (METEOR_DELTA * (ref_len - ref_func) + (1 - METEOR_DELTA) * ref_func)
        f_mean = precision * recall / (METEOR_ALPHA * precision + (1 - METEOR_ALPHA) * recall)
        average = (sums[..., 21] + sums[..., 22]) / 2
        penalty = METEOR_GAMMA * np.power(sums[..., 20] / average, METEOR_BETA)
        score = f_mean * (1 - penalty)
    return np.where((test_w > 0) & (ref_w > 0), score, 0.0)


def report_statistics(pairs: list[tuple[str, str, str]], scores: dict[str, dict[str, Any]], meteor: Any) -> dict[str, Any]:
    """Statistics of one result file. ``scores`` are pycocoevalcap's results for the same pairs (evaluator.compute_scores);
    the corpus scores from the summed statistics must agree with them."""
    bleu = bleu_statistics(pairs)
    met = meteor_statistics(meteor, pairs)
    rouge = np.asarray(scores["ROUGE_L"]["scores"], dtype=float)
    point = list(bleu_from_sums(bleu.sum(0))) + [float(meteor_from_sums(met.sum(0))), float(rouge.mean())]
    reference = [scores[m]["mean"] for m in METRICS[:5]] + [float(rouge.mean())]
    difference = float(np.max(np.abs(np.asarray(point) - np.asarray(reference))))
    if not difference < 1e-9:
        raise RuntimeError(f"corpus scores differ from pycocoevalcap by {difference}")
    return {"bleu": bleu, "meteor": met, "rouge": rouge, "point": point, "max_diff_vs_pycocoevalcap": difference}


def resample_counts(n: int, samples: int, seed: int, skip: int = 0) -> np.ndarray:
    """How often each report is drawn in each resample (samples x n). ``skip`` advances the generator by that many
    resampling jobs of the same size first."""
    rng = np.random.default_rng(seed)
    for _ in range(skip):
        rng.integers(0, n, size=(samples, n))
    index = rng.integers(0, n, size=(samples, n))
    counts = np.zeros((samples, n), dtype=np.float64)
    np.add.at(counts, (np.arange(samples)[:, None], index), 1.0)
    return counts


def resampled(stats: dict[str, Any], counts: np.ndarray) -> np.ndarray:
    """The six metrics in every resample (samples x 6)."""
    return np.column_stack([bleu_from_sums(counts @ stats["bleu"]), meteor_from_sums(counts @ stats["meteor"]),
                            (counts @ stats["rouge"]) / counts.sum(1)])


def interval(stats: dict[str, Any], counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2.5th and 97.5th percentiles of the six metrics over the resamples."""
    low, high = np.percentile(resampled(stats, counts), [2.5, 97.5], axis=0)
    return low, high
