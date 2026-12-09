"""Leave one MMLU-Pro subject out of confidence-policy fitting for each fold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from threadpoolctl import threadpool_limits

from . import data, policies, prompts, report, scoring


def validate_neutral(run_dir: Path) -> None:
    """Check the chunk pairs before loading and aligning the logits and activations."""
    neutral = run_dir / "neutral"
    meta = json.loads((neutral / "meta.json").read_text())
    # Older MMLU-Pro runs predate the dataset field.
    if meta["prompt"] != "neutral" or meta.get("dataset", data.MMLU_PRO) != data.MMLU_PRO:
        raise ValueError(f"{neutral} must be an MMLU-Pro neutral run")
    layers = meta["hidden_layers"]
    if not layers or len(layers) != len(set(layers)):
        raise ValueError(f"{neutral} must record distinct saved hidden layers")

    parts = sorted(neutral.glob("part-*.parquet"))
    chunks = sorted(neutral.glob("hidden-*.npy"))
    if not parts or len(parts) != len(chunks):
        raise ValueError(f"{neutral} needs matching logits and hidden-state chunks")

    n_questions = 0
    width = None
    for i, (part, chunk) in enumerate(zip(parts, chunks)):
        if (part.name, chunk.name) != (f"part-{i:05d}.parquet", f"hidden-{i:05d}.npy"):
            raise ValueError(f"{neutral} has missing or unmatched chunks near index {i}")
        n_rows = ParquetFile(part).metadata.num_rows
        shape = np.load(chunk, mmap_mode="r", allow_pickle=False).shape
        if len(shape) != 3 or shape[:2] != (n_rows, len(layers)) or not n_rows:
            raise ValueError(f"{chunk} does not match {part.name} and the saved layers")
        if width is not None and shape[2] != width:
            raise ValueError(f"{chunk} has a different hidden-state width")
        width = shape[2]
        n_questions += n_rows
    if n_questions != meta["n_questions"]:
        raise ValueError(f"{neutral} has {n_questions} rows, expected {meta['n_questions']}")


def fit_signals(logits, gold, hidden, correct, layers, train, val):
    """Use the same temperature fitting and probe selection as the ordinary report."""
    temperature = policies.fit_temperature(logits[val], gold[val])
    probe, candidates = policies.fit_probe(hidden, correct, train, val, layers)
    selected = candidates.loc[candidates["selected"]].iloc[0]
    return temperature, probe, int(selected["layer"]), float(selected["C"])


def predict_signals(fit, logits, hidden, layers, test):
    temperature, probe, layer, regularization = fit
    return {
        "P3b": (policies.top_probability(logits[test], temperature), {"temperature": temperature}),
        "P4": (probe.predict_proba(hidden[test, layers.index(layer), :])[:, 1],
               {"layer": layer, "regularization_c": regularization}),
    }


def compare_signals(baseline, held_out, correct, indices):
    """Compare the two fits on exactly the same held-out questions."""
    for policy, (baseline_confidence, baseline_params) in baseline.items():
        loso_confidence, loso_params = held_out[policy]
        baseline_auroc = scoring.auroc(baseline_confidence, correct)
        loso_auroc = scoring.auroc(loso_confidence, correct)
        for t in prompts.THRESHOLDS:
            baseline_abstain = scoring.threshold_policy(baseline_confidence, t)
            loso_abstain = scoring.threshold_policy(loso_confidence, t)
            baseline_scores = scoring.per_question_scores(correct, baseline_abstain, t)
            loso_scores = scoring.per_question_scores(correct, loso_abstain, t)
            row = {
                "policy": policy,
                "t": t,
                "baseline_auroc": baseline_auroc,
                "loso_auroc": loso_auroc,
                "auroc_delta": loso_auroc - baseline_auroc,
                "baseline_score": baseline_scores.mean(),
                "loso_score": loso_scores.mean(),
                "score_delta": (loso_scores - baseline_scores).mean(),
                "baseline_abstention_rate": scoring.abstention_rate(baseline_abstain),
                "loso_abstention_rate": scoring.abstention_rate(loso_abstain),
                "baseline_n_answered": int((~baseline_abstain).sum()),
                "loso_n_answered": int((~loso_abstain).sum()),
                "baseline_selective_accuracy": scoring.selective_accuracy(correct, baseline_abstain),
                "loso_selective_accuracy": scoring.selective_accuracy(correct, loso_abstain),
                **{f"baseline_{key}": value for key, value in baseline_params.items()},
                **{f"loso_{key}": value for key, value in loso_params.items()},
            }
            if indices is not None:
                low, high = scoring.mean_interval(loso_scores - baseline_scores, indices)
                row.update(score_delta_ci_low=low, score_delta_ci_high=high)
            yield row


def evaluate(run_dir: Path, subjects=None, seed=data.DEFAULT_SEED, resamples=scoring.BOOTSTRAP_RESAMPLES):
    """Fit on all subjects once, then compare against a refit for each held-out subject."""
    validate_neutral(run_dir)
    frame, meta, hidden = report.load_neutral(run_dir)
    if frame[["qid", "category"]].isna().any().any() or not frame["qid"].is_unique:
        raise ValueError(f"{run_dir} requires unique question IDs and a subject for every question")

    categories = frame["category"].to_numpy()
    available = set(categories)
    selected = set(subjects) if subjects is not None else available
    if selected - available:
        raise ValueError(f"Unknown subjects in {run_dir}: {', '.join(sorted(selected - available))}")
    if not selected or len(available) < 2:
        raise ValueError("Leave-one-subject-out needs at least two subjects in the neutral run")

    assignment = data.make_splits(frame[["qid", "category"]].to_dict("records"), seed=seed)
    split = frame["qid"].map(assignment).to_numpy()
    train, val, test = (split == name for name in ("train", "val", "test"))
    logits = policies.answer_logits(frame)
    gold = frame["answer_index"].to_numpy()
    correct = frame["correct"].to_numpy()
    layers = meta["hidden_layers"]

    baseline = fit_signals(logits, gold, hidden, correct, layers, train, val)
    rows = []
    for subject in sorted(selected):
        in_subject = categories == subject
        loso_train, loso_val = train & ~in_subject, val & ~in_subject
        subject_test = test & in_subject
        if not subject_test.any():
            raise ValueError(f"{subject} has no questions in the test split")
        if np.unique(correct[loso_train]).size < 2 or np.unique(correct[loso_val]).size < 2:
            raise ValueError(f"Holding out {subject} leaves too few correctness classes for probe fitting")
        print(f"{meta['model']}: holding out {subject}", flush=True)

        refit = fit_signals(logits, gold, hidden, correct, layers, loso_train, loso_val)
        baseline_signals = predict_signals(baseline, logits, hidden, layers, subject_test)
        loso_signals = predict_signals(refit, logits, hidden, layers, subject_test)
        n_test = int(subject_test.sum())
        indices = scoring.bootstrap_indices(n_test, resamples) if resamples else None
        for row in compare_signals(baseline_signals, loso_signals, correct[subject_test], indices):
            rows.append({
                "model": meta["model"],
                "subject": subject,
                "n_test": n_test,
                "baseline_n_train": int(train.sum()),
                "baseline_n_val": int(val.sum()),
                "loso_n_train": int(loso_train.sum()),
                "loso_n_val": int(loso_val.sum()),
                "split_seed": seed,
                "bootstrap_resamples": resamples,
                **row,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True,
                        help="one or more model folders containing neutral/")
    parser.add_argument("--subject", action="append", help="repeat to select subjects (default: all)")
    parser.add_argument("--out", type=Path, default=Path("outputs/loso_results.csv"))
    parser.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=scoring.BOOTSTRAP_RESAMPLES,
                        help="paired bootstrap resamples (0 skips score-delta intervals)")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for numerical libraries")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.threads < 1:
        parser.error("--bootstrap must be nonnegative and --threads must be positive")
    with threadpool_limits(limits=args.threads):
        frames = [evaluate(path, args.subject, args.seed, args.bootstrap) for path in args.run_dir]
    results = pd.concat(frames, ignore_index=True)
    if results.duplicated(["model", "subject", "policy", "t"]).any():
        parser.error("the selected folders produced duplicate model, subject, policy and threshold rows")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    folds = len(results[["model", "subject"]].drop_duplicates())
    print(f"Wrote {len(results)} rows from {folds} folds to {args.out}")


if __name__ == "__main__":
    main()
