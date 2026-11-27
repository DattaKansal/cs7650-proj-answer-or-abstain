import numpy as np
import pytest

from src import scoring


def test_proposal_example_sixty_percent_accuracy():
    # A model that is right 60% of the time and always answers: +0.2 at t=0.5, -0.6 at t=0.75.
    correct = [True, True, True, False, False]
    abstain = [False] * 5
    assert scoring.penalized_score(correct, abstain, 0.5) == pytest.approx(0.2)
    assert scoring.penalized_score(correct, abstain, 0.75) == pytest.approx(-0.6)


def test_penalties_match_thresholds():
    wrong, answered = [False], [False]
    for t, pen in [(0.0, 0.0), (0.5, 1.0), (0.75, 3.0), (0.9, 9.0)]:
        assert scoring.penalized_score(wrong, answered, t) == pytest.approx(-pen)


def test_abstention_scores_zero_and_is_excluded_from_selective_accuracy():
    correct = [True, False, False, True]
    abstain = [False, True, True, False]
    assert scoring.penalized_score(correct, abstain, 0.9) == pytest.approx(0.5)
    assert scoring.abstention_rate(abstain) == 0.5
    assert scoring.selective_accuracy(correct, abstain) == 1.0


def test_selective_accuracy_nan_when_everything_abstained():
    assert np.isnan(scoring.selective_accuracy([True, False], [True, True]))


def test_threshold_policy_never_abstains_at_zero():
    conf = np.array([0.0, 0.1, 0.5, 0.75, 1.0])
    assert not scoring.threshold_policy(conf, 0.0).any()
    assert scoring.threshold_policy(conf, 0.75).tolist() == [True, True, True, False, False]


def test_oracle_has_zero_regret_and_beats_always_answer():
    reference = np.array([True, False, True, False, False])
    oracle_abstain = ~reference
    for t in (0.0, 0.5, 0.75, 0.9):
        score = scoring.penalized_score(reference, oracle_abstain, t)
        assert score == pytest.approx(scoring.oracle_score(reference))
        assert scoring.regret(score, reference) == pytest.approx(0.0)
        assert score >= scoring.always_answer_score(reference, t)


def test_random_abstention_matches_simulation():
    rng = np.random.default_rng(0)
    reference = rng.random(2000) < 0.4
    expected = scoring.random_abstention_score(reference, 0.3, 0.75)
    simulated = np.mean(
        [scoring.penalized_score(reference, rng.random(2000) < 0.3, 0.75) for _ in range(300)]
    )
    assert simulated == pytest.approx(expected, abs=0.02)


def test_summarize_keys_and_consistency():
    reference = np.array([True, True, False, False])
    out = scoring.summarize(reference, [False, False, True, False], reference, 0.5)
    assert out["score"] == pytest.approx(0.25)
    assert out["regret"] == pytest.approx(0.25)
    assert out["abstention_rate"] == 0.25


def test_risk_coverage_and_aurc():
    conf = [0.9, 0.8, 0.7, 0.6]
    coverage, risk = scoring.risk_coverage(conf, [True, True, False, False])
    assert coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 0.5])
    # A confidence ranking that puts errors last has lower AURC than the reverse.
    assert scoring.aurc(conf, [True, True, False, False]) < scoring.aurc(
        conf, [False, False, True, True]
    )


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    assert scoring.expected_calibration_error([1.0, 1.0, 0.0], [True, True, False]) == 0.0
    assert scoring.expected_calibration_error([0.95] * 4, [False] * 4) == pytest.approx(0.95)


def test_bootstrap_indices_are_deterministic_and_in_range():
    indices = scoring.bootstrap_indices(50, resamples=20)
    assert indices.shape == (20, 50)
    assert indices.min() >= 0 and indices.max() < 50
    np.testing.assert_array_equal(indices, scoring.bootstrap_indices(50, resamples=20))
    assert not np.array_equal(indices, scoring.bootstrap_indices(50, resamples=20, seed=1))


def test_mean_interval_brackets_the_score_and_narrows_with_more_questions():
    rng = np.random.default_rng(0)
    widths = {}
    for n in (60, 6000):
        correct = rng.random(n) < 0.4
        scores = scoring.per_question_scores(correct, np.zeros(n, dtype=bool), 0.75)
        low, high = scoring.mean_interval(scores, scoring.bootstrap_indices(n, resamples=500))
        assert low <= scores.mean() <= high
        widths[n] = high - low
    assert widths[6000] < widths[60] / 5


def test_paired_comparison_detects_a_real_improvement():
    rng = np.random.default_rng(0)
    n = 2000
    correct = rng.random(n) < 0.4
    nothing = np.zeros(n, dtype=bool)
    # The better policy abstains on a tenth of the questions it would have got wrong.
    abstain = (rng.random(n) < 0.1) & ~correct
    answering = scoring.per_question_scores(correct, nothing, 0.9)
    abstaining = scoring.per_question_scores(correct, abstain, 0.9)
    out = scoring.compare_policies(
        abstaining, answering, scoring.bootstrap_indices(n, resamples=1000)
    )
    assert out["difference"] == pytest.approx(abstaining.mean() - answering.mean())
    assert out["ci_low"] > 0 and out["p_value"] < 0.01


def test_paired_comparison_of_identical_policies_shows_no_difference():
    scores = scoring.per_question_scores([True, False, True, True], [False] * 4, 0.5)
    out = scoring.compare_policies(scores, scores, scoring.bootstrap_indices(4, resamples=100))
    assert (out["difference"], out["ci_low"], out["ci_high"]) == (0.0, 0.0, 0.0)
    assert out["p_value"] == 1.0


def test_pairing_is_far_tighter_than_comparing_two_separate_intervals():
    """The point of pairing: at t = 0.9 each score swings wildly, the difference barely does."""
    rng = np.random.default_rng(0)
    n = 2000
    correct = rng.random(n) < 0.4
    nothing = np.zeros(n, dtype=bool)
    abstain = (rng.random(n) < 0.02) & ~correct  # the policies differ on 2% of questions
    answering = scoring.per_question_scores(correct, nothing, 0.9)
    abstaining = scoring.per_question_scores(correct, abstain, 0.9)
    indices = scoring.bootstrap_indices(n, resamples=1000)

    paired = scoring.compare_policies(abstaining, answering, indices)
    width = paired["ci_high"] - paired["ci_low"]
    separate = [scoring.mean_interval(s, indices) for s in (answering, abstaining)]
    independent = sum((high - low) ** 2 for low, high in separate) ** 0.5
    assert width < independent / 5
    assert paired["ci_low"] > 0  # and the improvement is still visible


def test_summarize_adds_an_interval_only_when_asked():
    correct, abstain = [True, False, True, True], [False, True, False, False]
    point = scoring.summarize(correct, abstain, correct, 0.5)
    assert "score_ci_low" not in point
    with_ci = scoring.summarize(correct, abstain, correct, 0.5, scoring.bootstrap_indices(4, 200))
    assert with_ci["score_ci_low"] <= point["score"] <= with_ci["score_ci_high"]
    assert {k: v for k, v in with_ci.items() if not k.endswith(("_ci_low", "_ci_high"))} == point


def test_auroc_matches_sklearn_including_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    correct = rng.random(400) < 0.4
    for confidence in (
        rng.random(400),
        np.round(rng.random(400), 1),  # heavy ties, as the saturated P3 signal has
        np.where(correct, 0.9, 0.9),  # every value tied: AUROC is exactly 0.5
    ):
        assert scoring.auroc(confidence, correct) == pytest.approx(
            roc_auc_score(correct, confidence)
        )


def test_auroc_is_nan_without_both_classes():
    assert np.isnan(scoring.auroc([0.1, 0.9], [True, True]))
    assert np.isnan(scoring.auroc([0.1, 0.9], [False, False]))


def test_auroc_interval_brackets_the_point_estimate_and_narrows_with_more_questions():
    rng = np.random.default_rng(0)
    widths = {}
    for n in (80, 4000):
        correct = rng.random(n) < 0.4
        confidence = np.clip(0.5 + 0.25 * correct + rng.normal(0, 0.2, n), 0, 1)
        point = scoring.auroc(confidence, correct)
        low, high = scoring.auroc_interval(
            confidence, correct, scoring.bootstrap_indices(n, resamples=400)
        )
        assert low <= point <= high
        widths[n] = high - low
    assert widths[4000] < widths[80] / 3


def test_auroc_interval_survives_single_class_resamples():
    # Two correct answers out of eight: plenty of resamples hold none of them.
    correct = np.array([True, True] + [False] * 6)
    confidence = np.linspace(1, 0, 8)
    low, high = scoring.auroc_interval(
        confidence, correct, scoring.bootstrap_indices(8, resamples=200)
    )
    assert np.isfinite([low, high]).all() and low <= high


def test_summarize_interval_for_regret_matches_its_point_estimate():
    correct, abstain = [True, False, True, True], [False, True, False, False]
    row = scoring.summarize(correct, abstain, correct, 0.5, scoring.bootstrap_indices(4, 400))
    assert row["regret_ci_low"] <= row["regret"] <= row["regret_ci_high"]
    # Regret is the oracle minus the policy, question by question.
    per_question = scoring.per_question_regret(correct, abstain, correct, 0.5)
    assert per_question.mean() == pytest.approx(row["regret"])
