"""Dataset loading: MMLU-Pro with stratified train/val/test splits, and GPQA Diamond.

MMLU-Pro is the primary set and the only one that is split; GPQA Diamond is the
out-of-distribution set, scored as a whole with signals fitted on MMLU-Pro.

Usage:
    python -m src.data                           # MMLU-Pro -> data/mmlu_pro_splits.json
    python -m src.data --dataset gpqa_diamond    # check the GPQA loader (writes no splits)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .prompts import ANSWER_LETTERS

MMLU_PRO, GPQA_DIAMOND = "mmlu_pro", "gpqa_diamond"
DATASETS = (MMLU_PRO, GPQA_DIAMOND)

MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"
GPQA_REPO = "Idavidrein/gpqa"  # gated: accept the terms on the Hub and log in first
GPQA_CONFIG = "gpqa_diamond"
GPQA_SPLIT = "train"  # the only split GPQA ships; it is an evaluation set, not training data
# The correct answer first, so that dropping duplicate option texts always keeps it.
GPQA_OPTION_COLUMNS = (
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)
GPQA_COLUMNS = ("Question", "High-level domain", "Record ID") + GPQA_OPTION_COLUMNS

MAX_OPTIONS = 10
MATH_HEAVY = frozenset({"math", "physics", "chemistry", "engineering"})
SPLIT_FRACTIONS = (("train", 0.6), ("val", 0.2), ("test", 0.2))
DEFAULT_SPLIT_PATH = Path("data/mmlu_pro_splits.json")
DEFAULT_SEED = 0


def clean_options(options: list[str], answer_index: int) -> tuple[list[str], int]:
    """Drop "N/A" padding options and return the options with the remapped answer index."""
    kept = [(i, o) for i, o in enumerate(options) if o.strip() != "N/A"]
    positions = [pos for pos, (i, _) in enumerate(kept) if i == answer_index]
    if not positions:
        raise ValueError("the correct option was removed as N/A padding")
    return [o for _, o in kept], positions[0]


def load_mmlu_pro() -> list[dict]:
    """Return the MMLU-Pro test set as a list of question dicts."""
    from datasets import load_dataset

    questions = []
    for row in load_dataset(MMLU_PRO_REPO, split="test"):
        options, answer_index = clean_options(row["options"], row["answer_index"])
        if not 2 <= len(options) <= MAX_OPTIONS:
            raise ValueError(f"question {row['question_id']} has {len(options)} options")
        questions.append(
            {
                "qid": int(row["question_id"]),
                "question": row["question"],
                "options": options,
                "answer_index": answer_index,
                "category": row["category"],
                "math_heavy": row["category"] in MATH_HEAVY,
            }
        )
    return questions


def gpqa_question(row: dict, qid: int, seed: int = DEFAULT_SEED) -> dict:
    """Turn one GPQA row into a question dict, with its answer options shuffled.

    GPQA keeps the correct answer in its own column, so the options have to be permuted:
    left in file order the answer would always be letter A. The permutation is keyed on
    (seed, qid) so it is identical across models, prompts and reruns without being stored.
    """
    missing = [column for column in GPQA_COLUMNS if column not in row]
    if missing:
        raise ValueError(f"GPQA row {qid} is missing columns {missing}; it has {sorted(row)}")
    question = str(row["Question"]).strip()
    texts = [str(row[column]).strip() for column in GPQA_OPTION_COLUMNS]
    if not question or not all(texts):
        raise ValueError(f"GPQA row {qid} has an empty question or option")

    # A few Diamond questions repeat a distractor verbatim. Keeping both copies would make
    # two letters correct-or-wrong together, so we drop duplicates and let the question have
    # fewer than four options; the correct answer is first in `texts`, so it always survives.
    options = list(dict.fromkeys(texts))
    order = np.random.default_rng([seed, qid]).permutation(len(options))
    category = str(row["High-level domain"]).strip().lower()
    return {
        "qid": qid,
        "question": question,
        "options": [options[i] for i in order],
        "answer_index": int(np.flatnonzero(order == 0)[0]),
        "category": category,
        "math_heavy": category in MATH_HEAVY,
        "record_id": str(row["Record ID"]),
    }


def load_gpqa_diamond(
    seed: int = DEFAULT_SEED,
    repo: str = GPQA_REPO,
    config: str | None = GPQA_CONFIG,
    split: str = GPQA_SPLIT,
) -> list[dict]:
    """Return GPQA Diamond as question dicts, keyed by row index.

    `repo`, `config` and `split` are overridable so the loader can be pointed at a copy of
    the dataset; the defaults are the canonical gated release.
    """
    from datasets import load_dataset

    rows = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    return [gpqa_question(row, qid, seed) for qid, row in enumerate(rows)]


def load_questions(dataset: str = MMLU_PRO, seed: int = DEFAULT_SEED) -> list[dict]:
    """Load one of the evaluation sets by name (see DATASETS)."""
    if dataset == MMLU_PRO:
        return load_mmlu_pro()
    if dataset == GPQA_DIAMOND:
        return load_gpqa_diamond(seed=seed)
    raise ValueError(f"unknown dataset: {dataset!r}; expected one of {list(DATASETS)}")


def make_splits(questions: list[dict], seed: int = DEFAULT_SEED) -> dict[int, str]:
    """Assign each question to train/val/test (60/20/20), stratified by category."""
    by_category: dict[str, list[int]] = defaultdict(list)
    for q in questions:
        by_category[q["category"]].append(q["qid"])

    rng = np.random.default_rng(seed)
    assignment: dict[int, str] = {}
    for category in sorted(by_category):
        qids = np.array(sorted(by_category[category]))
        qids = qids[rng.permutation(len(qids))]
        n_train = round(SPLIT_FRACTIONS[0][1] * len(qids))
        n_val = round(SPLIT_FRACTIONS[1][1] * len(qids))
        for qid in qids[:n_train]:
            assignment[int(qid)] = "train"
        for qid in qids[n_train : n_train + n_val]:
            assignment[int(qid)] = "val"
        for qid in qids[n_train + n_val :]:
            assignment[int(qid)] = "test"
    return assignment


def save_splits(assignment: dict[int, str], path: Path = DEFAULT_SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in sorted(assignment.items())}))


def load_splits(path: Path = DEFAULT_SPLIT_PATH) -> dict[int, str]:
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=MMLU_PRO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_SPLIT_PATH)
    args = parser.parse_args()

    questions = load_questions(args.dataset, seed=args.seed)
    print(f"{args.dataset}: {len(questions)} questions")
    print("options per question:", dict(sorted(Counter(len(q['options']) for q in questions).items())))
    for category, n in sorted(Counter(q["category"] for q in questions).items()):
        print(f"  {category:20s} {n:5d}{'  (math-heavy)' if category in MATH_HEAVY else ''}")

    if args.dataset != MMLU_PRO:
        # GPQA is evaluated whole, so there is nothing to split; show that shuffling spread
        # the answer over the letters and print one question to eyeball.
        letters = Counter(ANSWER_LETTERS[q["answer_index"]] for q in questions)
        print("answer letter:", dict(sorted(letters.items())))
        q = questions[0]
        print(f"example (qid {q['qid']}, {q['record_id']}): {q['question'][:90]}...")
        for i, option in enumerate(q["options"]):
            mark = " <- correct" if i == q["answer_index"] else ""
            print(f"  {ANSWER_LETTERS[i]}. {option[:70]}{mark}")
        return

    assignment = make_splits(questions, seed=args.seed)
    save_splits(assignment, args.out)
    print(f"splits -> {args.out}")
    print("split sizes:", dict(Counter(assignment.values())))


if __name__ == "__main__":
    main()
