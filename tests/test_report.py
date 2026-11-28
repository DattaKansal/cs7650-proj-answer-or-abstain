"""End-to-end tests of the report pipeline on synthetic runs (see tests/synthetic.py)."""
import sys

import numpy as np
import pandas as pd
import pytest
import synthetic

from src import data, prompts, report


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return synthetic.build_tree(tmp_path_factory.mktemp("outputs"))


@pytest.fixture(scope="module")
def mmlu(run_dir):
    return report.evaluate(run_dir)


def test_evaluate_scores_every_policy_on_the_mmlu_pro_test_split(mmlu):
    results, summary = mmlu["results"], mmlu["summary"]
    assert set(results["policy"]) == {"P1", "P2", "P3", "P3b", "P4"}
    assert set(results["subset"]) == {"all", "math_heavy", "other"}
    assert len(results) == 5 * 3 * len(prompts.THRESHOLDS)
    assert summary["dataset"] == data.MMLU_PRO
    assert summary["n_test"] == 64  # 320 questions, 20% of each of the four categories
    assert set(results.loc[results["subset"] == "all", "n"]) == {64}
    # The synthetic hidden states only carry the signal in the last saved layer.
    assert mmlu["fit"]["layer"] == synthetic.HIDDEN_LAYERS[-1]
    assert mmlu["signals"].set_index("policy").loc["P4", "auroc"] > 0.6


def test_fit_round_trips_through_joblib(tmp_path, mmlu):
    path = tmp_path / "fit.joblib"
    report.save_fit(mmlu["fit"], path)
    loaded = report.load_fit(path)
    assert loaded["layer"] == mmlu["fit"]["layer"]
    assert loaded["temperature"] == pytest.approx(mmlu["fit"]["temperature"])
    x = np.random.default_rng(0).normal(size=(8, synthetic.WIDTH))
    np.testing.assert_allclose(
        loaded["probe"].predict_proba(x), mmlu["fit"]["probe"].predict_proba(x)
    )


def test_transfer_reuses_the_fit_and_scores_every_question(run_dir, mmlu):
    transfer = report.evaluate_transfer(run_dir, data.GPQA_DIAMOND, mmlu["fit"])
    results, summary = transfer["results"], transfer["summary"]
    assert summary["dataset"] == data.GPQA_DIAMOND
    assert summary["n_questions"] == 120
    assert summary["fitted_on"]["dataset"] == data.MMLU_PRO
    assert summary["fitted_on"]["temperature"] == mmlu["fit"]["temperature"]
    assert summary["fitted_on"]["probe_layer"] == mmlu["fit"]["layer"]
    # Nothing is fitted here, so there is no layer sweep and no new fit to save.
    assert "probe_layers" not in transfer and "fit" not in transfer
    # No split: every question is scored, and the subsets partition them.
    assert set(results.loc[results["subset"] == "all", "n"]) == {120}
    subset_sizes = {s: results.loc[results["subset"] == s, "n"].iloc[0] for s in ("math_heavy", "other")}
    assert subset_sizes["math_heavy"] + subset_sizes["other"] == 120
    # At t = 0 nothing abstains, so each thresholded policy scores its own accuracy.
    at_zero = results[(results["t"] == 0) & (results["subset"] == "all")]
    assert (at_zero["abstention_rate"] == 0).all()
    assert at_zero.set_index("policy").loc["P4", "score"] == pytest.approx(summary["accuracy"])


def test_transfer_refuses_a_run_the_fit_does_not_match(run_dir, mmlu):
    mismatches = [
        ({"model": "other/model"}, "the fit is for other/model"),
        ({"prefill": "Answer:"}, "prefill"),
        ({"layer": 99}, "did not save"),
    ]
    for override, message in mismatches:
        with pytest.raises(ValueError, match=message):
            report.evaluate_transfer(run_dir, data.GPQA_DIAMOND, mmlu["fit"] | override)


def test_load_fit_says_what_to_run_when_there_is_no_fit(tmp_path):
    with pytest.raises(SystemExit, match="src.report"):
        report.load_fit(tmp_path / "missing.joblib")


def test_transfer_figures_skip_the_probe_sweep(tmp_path, run_dir, mmlu):
    transfer = report.evaluate_transfer(run_dir, data.GPQA_DIAMOND, mmlu["fit"])
    report.make_figures(
        transfer["results"], transfer["curves"], tmp_path,
        transfer["summary"]["model"], transfer["summary"]["accuracy"],
        report.DATASET_LABELS[data.GPQA_DIAMOND],
    )
    written = sorted(p.name for p in tmp_path.glob("*.png"))
    assert written == ["abstention_vs_t.png", "risk_coverage.png", "score_vs_t.png"]


def test_comparisons_pair_every_policy_against_answering_everything_and_against_p1(mmlu):
    comparisons = mmlu["comparisons"]
    assert set(comparisons["reference"]) == {"always_answer", "P1"}
    assert not ((comparisons["policy"] == "P1") & (comparisons["reference"] == "P1")).any()
    assert len(comparisons) == 9 * 3 * len(prompts.THRESHOLDS)  # 5 policies x 2 refs, less P1/P1
    assert comparisons["p_value"].between(0, 1).all()
    assert (comparisons["ci_low"] <= comparisons["ci_high"]).all()
    # At t = 0 a thresholded policy never abstains, so it *is* answering everything.
    at_zero = comparisons[(comparisons["t"] == 0) & (comparisons["reference"] == "always_answer")]
    thresholded = at_zero[at_zero["policy"] != "P1"]
    assert (thresholded["difference"] == 0).all()
    assert (thresholded["p_value"] == 1).all()


def test_score_intervals_bracket_the_scores(mmlu):
    results = mmlu["results"]
    assert (results["score_ci_low"] <= results["score"]).all()
    assert (results["score"] <= results["score_ci_high"]).all()
    assert (results["regret_ci_low"] <= results["regret"]).all()
    assert (results["regret"] <= results["regret_ci_high"]).all()
    signals = mmlu["signals"]
    assert (signals["auroc_ci_low"] <= signals["auroc"]).all()
    assert (signals["auroc"] <= signals["auroc_ci_high"]).all()
    assert mmlu["summary"]["bootstrap"] == {"resamples": report.RESAMPLES, "level": 0.95}


def test_bootstrap_can_be_switched_off(run_dir):
    without = report.evaluate(run_dir, resamples=0)
    assert without["comparisons"].empty
    assert "score_ci_low" not in without["results"]
    assert "regret_ci_low" not in without["results"]
    assert "auroc_ci_low" not in without["signals"]
    assert without["summary"]["bootstrap"]["resamples"] == 0


def test_transfer_also_reports_paired_comparisons(run_dir, mmlu):
    transfer = report.evaluate_transfer(run_dir, data.GPQA_DIAMOND, mmlu["fit"])
    comparisons = transfer["comparisons"]
    assert set(comparisons["reference"]) == {"always_answer", "P1"}
    assert set(comparisons["n"]) == set(transfer["results"]["n"])
    assert (comparisons["p_value"] > 0).all()  # the +1 smoothing keeps it off zero


def test_report_cli_exports_subject_results(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["src.report", "--run-dir", str(run_dir), "--out", str(tmp_path), "--bootstrap", "0"],
    )
    report.main()

    subjects = pd.read_csv(tmp_path / "subject_results.csv")
    overall = pd.read_csv(tmp_path / "results.csv").query("subset == 'all'")
    assert not subjects.duplicated(["subject", "policy", "t"]).any()
    assert len(subjects) == 4 * len(overall)
    assert set(subjects["n"]) == {16}
    for row in overall.itertuples():
        group = subjects[(subjects["policy"] == row.policy) & (subjects["t"] == row.t)]
        assert group["n"].sum() == row.n
        assert np.average(group["score"], weights=group["n"]) == pytest.approx(row.score)
        assert np.average(group["abstention_rate"], weights=group["n"]) == pytest.approx(
            row.abstention_rate
        )
        answered = group["n"] * (1 - group["abstention_rate"])
        if answered.sum():
            assert np.average(
                group["selective_accuracy"].fillna(0), weights=answered
            ) == pytest.approx(row.selective_accuracy)
        assert group.loc[answered == 0, "selective_accuracy"].isna().all()
