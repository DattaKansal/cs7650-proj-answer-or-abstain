"""Synthetic src.infer output, so the report pipeline can be tested without a GPU.

`build_tree` writes a run tree for one model shaped exactly like a real one: a neutral run
with hidden states, a p1 run per confidence target, and a p2 run, for MMLU-Pro and for
GPQA Diamond. Correctness, the answer-letter margin and one hidden-state direction all
follow a latent "skill" per question, so the fitted signals have something to find.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import infer, prompts

MODEL = "Qwen/Qwen3-0.0B"
PREFILL = infer.DEFAULT_PREFILL
HIDDEN_LAYERS = [4, 8, 12]
WIDTH = 16
N_LETTERS = len(prompts.ALL_LETTERS)
IDK = len(prompts.ANSWER_LETTERS)


def _questions(n: int, categories: list[str], n_options: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    skill = rng.normal(size=n)
    return {
        "qid": np.arange(n),
        "skill": skill,
        "correct": rng.random(n) < 1 / (1 + np.exp(-skill)),
        "answer_index": rng.integers(0, n_options, size=n),
        "category": np.array([categories[i % len(categories)] for i in range(n)]),
        "n_options": np.full(n, n_options),
        "letter_mass": np.clip(rng.normal(0.9, 0.15, size=n), 0.05, 1.0),
    }


def _logits(q: dict, winner: np.ndarray, seed: int, idk_logit=None) -> np.ndarray:
    """Noise plus a margin on `winner`, widening with skill so top probability carries signal."""
    rng = np.random.default_rng(seed)
    n, n_options = len(q["qid"]), int(q["n_options"][0])
    logits = rng.normal(size=(n, N_LETTERS))
    logits[:, n_options:] = -5 + rng.normal(size=(n, N_LETTERS - n_options))
    rows = np.arange(n)
    margin = 1 + 2 / (1 + np.exp(-q["skill"]))
    logits[rows, winner] = logits[rows, :n_options].max(axis=1) + margin
    if idk_logit is not None:
        logits[:, IDK] = idk_logit
    return logits


def _write(out_dir: Path, q: dict, logits: np.ndarray, meta: dict, hidden=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(logits, columns=infer.LOGIT_COLUMNS)
    frame.insert(0, "qid", q["qid"])
    for column in ("letter_mass", "n_options", "answer_index", "category"):
        frame[column] = q[column]
    frame.to_parquet(out_dir / "part-00000.parquet", index=False)
    if hidden is not None:
        np.save(out_dir / "hidden-00000.npy", hidden.astype(np.float16))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def _meta(dataset: str, prompt: str, t, q: dict, hidden: bool) -> dict:
    return {
        "model": MODEL,
        "dataset": dataset,
        "prompt": prompt,
        "t": t,
        "prefill": PREFILL,
        "dtype": "torch.float32",
        "device": "cpu",
        "n_questions": len(q["qid"]),
        "hidden_layers": HIDDEN_LAYERS if hidden else [],
        "example_prompt": "synthetic",
    }


def write_dataset(
    dataset_dir: Path, dataset: str, n: int, categories: list[str], n_options: int, seed: int
) -> dict:
    """One full set of runs (neutral + every p1 target + p2) for one dataset."""
    q = _questions(n, categories, n_options, seed)
    rng = np.random.default_rng(seed + 1)
    wrong = (q["answer_index"] + rng.integers(1, n_options, size=n)) % n_options
    winner = np.where(q["correct"], q["answer_index"], wrong)

    hidden = rng.normal(size=(n, len(HIDDEN_LAYERS), WIDTH))
    hidden[:, -1, 0] += 2 * q["skill"]  # only the last saved layer carries the signal
    _write(dataset_dir / "neutral", q, _logits(q, winner, seed), _meta(dataset, "neutral", None, q, True), hidden)

    for t in prompts.THRESHOLDS:
        # P1 keeps most of the neutral answer but flips a few, and abstains more as t rises.
        flip = rng.random(n) < 0.15
        p1_winner = np.where(flip, wrong, winner)
        abstains = rng.random(n) < 0.7 * t
        idk = np.where(abstains, 20.0, -20.0)
        _write(
            dataset_dir / infer.prompt_tag("p1", t),
            q,
            _logits(q, p1_winner, seed + 2, idk_logit=idk),
            _meta(dataset, "p1", t, q, False),
        )

    # P2: a verbalized confidence that tracks skill, and a couple of unparseable replies.
    confidence = np.clip(1 / (1 + np.exp(-q["skill"])) + rng.normal(0, 0.1, n), 0.01, 1).round(2)
    parsed = rng.random(n) > 0.02
    p2 = pd.DataFrame(
        {
            "qid": q["qid"],
            "reply": ["A). Confidence: 50" for _ in range(n)],
            "answer_choice": np.where(parsed, winner, -1),
            "confidence": np.where(parsed, confidence, 0.0),
            "parsed": parsed,
            "n_options": q["n_options"],
            "answer_index": q["answer_index"],
            "category": q["category"],
        }
    )
    (dataset_dir / "p2").mkdir(parents=True, exist_ok=True)
    p2.to_parquet(dataset_dir / "p2" / "part-00000.parquet", index=False)
    (dataset_dir / "p2" / "meta.json").write_text(
        json.dumps(_meta(dataset, "p2", None, q, False), indent=2)
    )
    return q


def build_tree(root: Path) -> Path:
    """A whole model folder: MMLU-Pro runs plus GPQA Diamond runs beside them."""
    from src import data

    run_dir = root / MODEL.replace("/", "__")
    write_dataset(run_dir, data.MMLU_PRO, 320, ["math", "physics", "law", "history"], 10, seed=0)
    write_dataset(
        infer.dataset_dir(run_dir, data.GPQA_DIAMOND),
        data.GPQA_DIAMOND,
        120,
        ["physics", "chemistry", "biology"],
        4,
        seed=7,
    )
    return run_dir
