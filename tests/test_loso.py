import sys

import numpy as np
import pandas as pd
import pytest

import synthetic
from src import data, infer, loso, prompts, report


def test_loso_cli_matches_baseline_and_excludes_subject_from_fitting(tmp_path, monkeypatch):
    run_dir = synthetic.build_tree(tmp_path)
    frame = infer.load_run(run_dir / "neutral")
    assignment = data.make_splits(frame[["qid", "category"]].to_dict("records"))
    splits = frame["qid"].map(assignment).to_numpy()
    law = frame["category"].to_numpy() == "law"
    original_fit = loso.fit_signals
    recorded = []

    def capture_fit(logits, gold, hidden, correct, layers, train, val):
        recorded.append((train.copy(), val.copy()))
        return original_fit(logits, gold, hidden, correct, layers, train, val)

    monkeypatch.setattr(loso, "fit_signals", capture_fit)
    out = tmp_path / "loso.csv"
    monkeypatch.setattr(
        sys, "argv", ["src.loso", "--run-dir", str(run_dir), "--subject", "law",
                      "--out", str(out), "--bootstrap", "20"],
    )
    loso.main()

    assert len(recorded) == 2
    for (train, val), excluded in zip(recorded, (np.zeros_like(law), law)):
        np.testing.assert_array_equal(train, (splits == "train") & ~excluded)
        np.testing.assert_array_equal(val, (splits == "val") & ~excluded)

    rows = pd.read_csv(out)
    assert set(rows["policy"]) == {"P3b", "P4"}
    assert set(rows["subject"]) == {"law"}
    assert set(rows["n_test"]) == {int((law & (splits == "test")).sum())}
    assert len(rows) == 2 * len(prompts.THRESHOLDS)
    assert (rows["score_delta_ci_low"] <= rows["score_delta_ci_high"]).all()
    expected = report.evaluate(run_dir, resamples=0)["subject_results"].set_index(
        ["subject", "policy", "t"]
    )
    for row in rows.itertuples():
        reference = expected.loc[(row.subject, row.policy, row.t)]
        assert row.baseline_score == pytest.approx(reference["score"])
        assert row.baseline_abstention_rate == pytest.approx(reference["abstention_rate"])
        assert row.score_delta == pytest.approx(row.loso_score - row.baseline_score)


def test_loso_rejects_wrong_hidden_chunk_before_fit(tmp_path):
    run_dir = synthetic.build_tree(tmp_path)
    chunk = run_dir / "neutral" / "hidden-00000.npy"
    chunk.rename(chunk.with_name("hidden-00001.npy"))
    with pytest.raises(ValueError, match="unmatched chunks"):
        loso.evaluate(run_dir)
