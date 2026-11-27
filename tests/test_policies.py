from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data, infer, policies


def test_answer_logits_masks_missing_options():
    frame = pd.DataFrame([[0.0] * 11], columns=infer.LOGIT_COLUMNS)
    frame["n_options"] = 4
    logits = policies.answer_logits(frame)
    assert logits.shape == (1, 10)
    assert np.isfinite(logits[0, :4]).all() and np.isinf(logits[0, 4:]).all()
    assert policies.top_probability(logits)[0] == pytest.approx(0.25)


def test_fit_temperature_recovers_known_scale():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(5000, 10)) * 2
    probs = np.exp(true_logits) / np.exp(true_logits).sum(axis=1, keepdims=True)
    gold = np.array([rng.choice(10, p=p) for p in probs])
    overconfident = true_logits * 4  # a calibrated model would need temperature 4
    assert policies.fit_temperature(overconfident, gold) == pytest.approx(4, rel=0.1)
    assert policies.top_probability(overconfident).mean() > policies.top_probability(
        overconfident, 4
    ).mean()


def test_fit_probe_finds_the_informative_layer():
    rng = np.random.default_rng(0)
    n = 600
    correct = rng.random(n) < 0.4
    hidden = rng.normal(size=(n, 2, 16)).astype(np.float32)
    hidden[:, 1, 0] += 3 * correct  # only the second layer carries the signal
    index = np.arange(n)
    train, val = index < 360, (index >= 360) & (index < 480)
    probe, table = policies.fit_probe(hidden, correct, train, val, layers=[4, 8])
    assert int(table[table["selected"]]["layer"].iloc[0]) == 8
    confidence = probe.predict_proba(hidden[:, 1, :])[:, 1]  # layer 8 is position 1
    test = index >= 480
    assert confidence[test][correct[test]].mean() > confidence[test][~correct[test]].mean() + 0.3


def test_parse_reply_handles_prefilled_and_bad_replies():
    from src import generate

    assert generate.parse_reply(" C, Confidence: 70", 10, "Answer:") == (2, 0.7, True)
    assert generate.parse_reply(" C", 10, "Answer:") == (-1, 0.0, False)
    assert generate.parse_reply(" H, Confidence: 90", 4, "Answer:") == (-1, 0.0, False)
    prefill = "The answer is ("
    assert generate.parse_reply("C). Confidence: 85", 10, prefill) == (2, 0.85, True)
    assert generate.parse_reply("<letter>). Confidence: 80", 10, prefill) == (-1, 0.0, False)


def test_check_resumable_rejects_a_different_prefill(tmp_path):
    from src import infer

    infer.check_resumable(tmp_path, "The answer is (")  # empty directory is fine
    (tmp_path / "meta.json").write_text('{"prefill": "Answer:"}')
    (tmp_path / "part-00000.parquet").write_text("")
    infer.check_resumable(tmp_path, "Answer:")
    with pytest.raises(SystemExit):
        infer.check_resumable(tmp_path, "The answer is (")


def test_run_dir_keeps_mmlu_pro_in_place_and_separates_other_datasets():
    out = Path("outputs")
    assert infer.run_dir(out, "Qwen/Qwen3-4B", data.MMLU_PRO, "neutral") == Path(
        "outputs/Qwen__Qwen3-4B/neutral"
    )
    assert infer.run_dir(out, "Qwen/Qwen3-4B", data.GPQA_DIAMOND, "p1_t0.9") == Path(
        "outputs/Qwen__Qwen3-4B/gpqa_diamond/p1_t0.9"
    )
