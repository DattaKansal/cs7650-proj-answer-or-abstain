"""Penalized scoring, baselines, regret, paired bootstrap, risk-coverage and calibration.

Conventions: `correct` and `abstain` are boolean arrays with one entry per question.
`correct[i]` says whether the answer the policy would give is right; it is ignored where
`abstain[i]` is True. `reference_correct` is correctness under the neutral prompt, which
defines the oracle.
"""
from __future__ import annotations

import numpy as np

from .prompts import penalty


def _as_bool(x) -> np.ndarray:
    return np.asarray(x, dtype=bool)


def per_question_scores(correct, abstain, t: float) -> np.ndarray:
    """+1 if correct, -t/(1-t) if wrong, 0 if abstained."""
    correct, abstain = _as_bool(correct), _as_bool(abstain)
    scores = np.where(correct, 1.0, -penalty(t))
    return np.where(abstain, 0.0, scores)


def penalized_score(correct, abstain, t: float) -> float:
    return float(per_question_scores(correct, abstain, t).mean())


def abstention_rate(abstain) -> float:
    return float(_as_bool(abstain).mean())


def selective_accuracy(correct, abstain) -> float:
    """Accuracy on answered questions; NaN if every question was abstained on."""
    correct, abstain = _as_bool(correct), _as_bool(abstain)
    answered = ~abstain
    return float(correct[answered].mean()) if answered.any() else float("nan")


def threshold_policy(confidence, t: float) -> np.ndarray:
    """Abstain where confidence is below t (so nothing is abstained on at t = 0)."""
    return np.asarray(confidence, dtype=float) < t


def oracle_score(reference_correct) -> float:
    """Answer exactly the questions the model gets right: +1 each, 0 otherwise, for any t."""
    return float(_as_bool(reference_correct).mean())


def always_answer_score(reference_correct, t: float) -> float:
    reference_correct = _as_bool(reference_correct)
    return penalized_score(reference_correct, np.zeros_like(reference_correct), t)


def random_abstention_score(reference_correct, rate: float, t: float) -> float:
    """Expected score when abstaining uniformly at random on a fraction `rate` of questions."""
    return (1 - rate) * always_answer_score(reference_correct, t)


def regret(score: float, reference_correct) -> float:
    return oracle_score(reference_correct) - score


def per_question_regret(correct, abstain, reference_correct, t: float) -> np.ndarray:
    """The oracle minus the policy, question by question; its mean is `regret`."""
    oracle = _as_bool(reference_correct).astype(float)
    return oracle - per_question_scores(correct, abstain, t)


def auroc(confidence, correct) -> float:
    """AUROC as the rank-sum statistic, which ties handle as half a point each.

    Equivalent to sklearn's roc_auc_score but cheap enough to run on every bootstrap
    resample, and NaN rather than an error when a resample holds only one class.
    """
    from scipy.stats import rankdata

    confidence = np.asarray(confidence, dtype=float)
    correct = _as_bool(correct)
    n_correct = int(correct.sum())
    n_wrong = len(correct) - n_correct
    if n_correct == 0 or n_wrong == 0:
        return float("nan")
    ranks = rankdata(confidence)
    return float((ranks[correct].sum() - n_correct * (n_correct + 1) / 2) / (n_correct * n_wrong))


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_SEED = 0


def bootstrap_indices(n: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    """Question indices for each resample, drawn with replacement.

    One matrix is reused by every policy scored on the same questions, which is what makes
    the comparisons below paired: a resample that happens to hold easy questions lifts every
    policy at once, so their difference is not charged for that shared noise. Pairing matters
    here because a wrong answer costs t/(1-t), up to 9 points at t = 0.9, so the spread of
    any single policy's score dwarfs the gaps between policies.
    """
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n), dtype=np.int32)


def percentile_interval(values, level: float = BOOTSTRAP_LEVEL) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(np.asarray(values, dtype=float), [tail, 100 - tail])
    return float(low), float(high)


def mean_interval(per_question, indices, level: float = BOOTSTRAP_LEVEL) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of a per-question quantity.

    Used for the penalized score and for regret, which are both means over questions
    (see per_question_scores and per_question_regret).
    """
    per_question = np.asarray(per_question, dtype=float)
    return percentile_interval(per_question[indices].mean(axis=1), level)


AUROC_BLOCK = 256  # resamples per block, to bound peak memory on the gathered ranks


def auroc_interval(confidence, correct, indices, level: float = BOOTSTRAP_LEVEL):
    """Percentile bootstrap interval for AUROC, over the same resampled questions.

    Ranks every block of resamples at once; resamples that come out single-class carry no
    AUROC and are dropped, which only bites on tiny or near-perfect subsets.
    """
    from scipy.stats import rankdata

    confidence = np.asarray(confidence, dtype=float)
    correct = _as_bool(correct)
    values = []
    for start in range(0, len(indices), AUROC_BLOCK):
        block = indices[start : start + AUROC_BLOCK]
        resampled_correct = correct[block]
        n_correct = resampled_correct.sum(axis=1)
        n_wrong = block.shape[1] - n_correct
        ranks = rankdata(confidence[block], axis=1)
        rank_sum = (ranks * resampled_correct).sum(axis=1)
        usable = (n_correct > 0) & (n_wrong > 0)
        numerator = rank_sum - n_correct * (n_correct + 1) / 2
        values.append(
            np.where(usable, numerator / np.where(usable, n_correct * n_wrong, 1), np.nan)
        )
    values = np.concatenate(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    return percentile_interval(values, level)


def compare_policies(per_question, reference_per_question, indices, level=BOOTSTRAP_LEVEL):
    """Paired bootstrap on the score difference between two policies, question by question.

    Resampling the difference directly is the paired comparison: both policies see the same
    questions in every resample. `p_value` is the two-sided bootstrap p-value for "no
    difference", twice the smaller tail of the difference distribution, with the usual +1
    smoothing so that it is never exactly zero.
    """
    per_question = np.asarray(per_question, dtype=float)
    reference_per_question = np.asarray(reference_per_question, dtype=float)
    differences = (per_question - reference_per_question)[indices].mean(axis=1)
    resamples = len(differences)
    tails = (
        (1 + int((differences <= 0).sum())) / (resamples + 1),
        (1 + int((differences >= 0).sum())) / (resamples + 1),
    )
    low, high = percentile_interval(differences, level)
    return {
        "difference": float(per_question.mean() - reference_per_question.mean()),
        "ci_low": low,
        "ci_high": high,
        "p_value": min(1.0, 2 * min(tails)),
    }


def summarize(correct, abstain, reference_correct, t: float, indices=None) -> dict[str, float]:
    """All headline numbers for one policy at one threshold.

    Passing bootstrap `indices` adds confidence intervals for the score and for regret;
    without them the numbers are point estimates, which on a few hundred questions is not
    enough to tell two policies apart.
    """
    score = penalized_score(correct, abstain, t)
    rate = abstention_rate(abstain)
    row = {
        "t": t,
        "score": score,
        "abstention_rate": rate,
        "selective_accuracy": selective_accuracy(correct, abstain),
        "always_answer_score": always_answer_score(reference_correct, t),
        "always_abstain_score": 0.0,
        "random_matched_score": random_abstention_score(reference_correct, rate, t),
        "oracle_score": oracle_score(reference_correct),
        "regret": regret(score, reference_correct),
    }
    if indices is not None:
        low, high = mean_interval(per_question_scores(correct, abstain, t), indices)
        regret_low, regret_high = mean_interval(
            per_question_regret(correct, abstain, reference_correct, t), indices
        )
        row |= {
            "score_ci_low": low,
            "score_ci_high": high,
            "regret_ci_low": regret_low,
            "regret_ci_high": regret_high,
        }
    return row


def risk_coverage(confidence, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and selective risk as questions are answered from most to least confident."""
    confidence = np.asarray(confidence, dtype=float)
    correct = _as_bool(correct)
    order = np.argsort(-confidence, kind="stable")
    errors = np.cumsum(~correct[order])
    answered = np.arange(1, len(correct) + 1)
    return answered / len(correct), errors / answered


def aurc(confidence, correct) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage(confidence, correct)
    return float(risk.mean())


def expected_calibration_error(confidence, correct, n_bins: int = 10) -> float:
    """ECE with equal-width confidence bins."""
    confidence = np.asarray(confidence, dtype=float)
    correct = _as_bool(correct)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)
