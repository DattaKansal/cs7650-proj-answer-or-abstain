"""Fit the thresholded confidence signals on MMLU-Pro, then score every abstention policy.

Two steps, because the out-of-distribution evaluation has to reuse what MMLU-Pro fitted:

    python -m src.report --run-dir outputs/Qwen__Qwen3-1.7B
        Fits the temperature (P3b) and the probe (P4) on the MMLU-Pro train and val splits,
        scores every policy on its test split, and saves the fitted pair to
        <run-dir>/report/fit.joblib.

    python -m src.report --run-dir outputs/Qwen__Qwen3-1.7B --dataset gpqa_diamond
        Applies that saved temperature and probe to the GPQA Diamond runs and scores every
        policy on all of its questions. Nothing is refitted, which is the point: the
        signals have to transfer from MMLU-Pro, not be tuned on the new set.

Expects the runs produced by src.infer for one model and dataset: neutral (with hidden
states) and p1_t<t> for each confidence target. A p2 run from src.generate is picked up
where it exists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, generate, infer, policies, prompts, scoring

POLICY_LABELS = {
    "P1": "P1 prompt-only",
    "P3": "P3 answer probability",
    "P3b": "P3b + temperature",
    "P4": "P4 probe",
    "P2": "P2 verbalized",
}
# Categorical slots 1-5 of the validated palette, in slot order; baselines are neutral gray.
POLICY_COLORS = {
    "P1": "#2a78d6", "P3": "#eb6834", "P3b": "#1baf7a", "P4": "#eda100", "P2": "#e87ba4",
}
POLICY_MARKERS = {"P1": "o", "P3": "s", "P3b": "^", "P4": "D", "P2": "v"}
LOW_LETTER_MASS = 0.5
BASELINE_COLOR = "#6b6a63"
INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e4e3dd"

FIT_FILE = "fit.joblib"
RESAMPLES = scoring.BOOTSTRAP_RESAMPLES
DATASET_LABELS = {data.MMLU_PRO: "MMLU-Pro test", data.GPQA_DIAMOND: "GPQA Diamond"}


def load_p1(dataset_dir: Path, t: float, qids: pd.Series) -> pd.DataFrame:
    frame = infer.load_run(dataset_dir / infer.prompt_tag("p1", t)).set_index("qid")
    return frame.loc[qids].reset_index()


def load_neutral(dataset_dir: Path) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """The neutral run, its metadata and its hidden states, all in one row order."""
    frame = infer.load_run(dataset_dir / "neutral")
    meta = json.loads((dataset_dir / "neutral" / "meta.json").read_text())
    hidden = policies.load_hidden(dataset_dir / "neutral")
    if len(hidden) != len(frame):
        raise ValueError("hidden states and logits have different numbers of rows")
    return frame, meta, hidden


def collect_signals(dataset_dir, frame, hidden, temperature, probe, layer_position):
    """Each confidence signal paired with the correctness of the answer it would give."""
    logits = policies.answer_logits(frame)
    reference = frame["correct"].to_numpy()
    signals = {
        "P3": (policies.top_probability(logits), reference),
        "P3b": (policies.top_probability(logits, temperature), reference),
        "P4": (probe.predict_proba(hidden[:, layer_position, :])[:, 1], reference),
    }
    parsed = None
    if (dataset_dir / "p2").exists():
        p2 = generate.load_run(dataset_dir / "p2").set_index("qid")
        p2 = p2.loc[frame["qid"]].reset_index()
        signals["P2"] = (p2["confidence"].to_numpy(), p2["correct"].to_numpy())
        parsed = p2["parsed"].to_numpy()
    return signals, parsed


def subsets_of(frame: pd.DataFrame, mask: np.ndarray) -> dict[str, np.ndarray]:
    math_heavy = frame["category"].isin(data.MATH_HEAVY).to_numpy()
    return {"all": mask, "math_heavy": mask & math_heavy, "other": mask & ~math_heavy}


# The two questions worth a significance test: does the policy beat answering everything,
# and does it beat simply telling the model the rule?
COMPARISON_REFERENCES = ("always_answer", "P1")


def bootstrap_for(subsets: dict, resamples: int) -> dict:
    """One resampled-question matrix per subset, or None where the bootstrap is switched off."""
    return {
        subset: scoring.bootstrap_indices(int(mask.sum()), resamples) if resamples else None
        for subset, mask in subsets.items()
    }


def score_policies(dataset_dir, frame, signals, reference, subsets, bootstrap, *, by_subject=False):
    """Score P1 and every thresholded policy at each confidence target, per subset.

    Given bootstrap indices, the score and regret of each policy also get an interval, and
    every policy is compared against answering everything and against P1 on the same
    resampled questions.
    """
    rows, comparisons, flips = [], [], {}
    subject_rows = []
    subject_groups = {}
    if by_subject:
        categories = frame["category"].to_numpy()
        test = subsets["all"]
        subject_groups = {
            subject: test & (categories == subject)
            for subject in sorted(set(categories[test]))
        }
    for t in prompts.THRESHOLDS:
        p1 = load_p1(dataset_dir, t, frame["qid"])
        decisions = {"P1": (p1["correct"].to_numpy(), p1["abstain"].to_numpy())}
        for name, (confidence, correct) in signals.items():
            decisions[name] = (correct, scoring.threshold_policy(confidence, t))
        flips[t] = float((p1["answer_choice"] != frame["answer_choice"])[subsets["all"]].mean())

        for subset, mask in subsets.items():
            indices = bootstrap[subset]
            per_question = {
                name: scoring.per_question_scores(correct[mask], abstain[mask], t)
                for name, (correct, abstain) in decisions.items()
            }
            per_question["always_answer"] = scoring.per_question_scores(
                reference[mask], np.zeros(int(mask.sum()), dtype=bool), t
            )
            for name, (correct, abstain) in decisions.items():
                row = scoring.summarize(correct[mask], abstain[mask], reference[mask], t, indices)
                rows.append({"policy": name, "subset": subset, "n": int(mask.sum()), **row})
                if indices is None:
                    continue
                for other in COMPARISON_REFERENCES:
                    if other == name:
                        continue
                    comparisons.append(
                        {
                            "policy": name,
                            "reference": other,
                            "subset": subset,
                            "t": t,
                            "n": int(mask.sum()),
                            **scoring.compare_policies(
                                per_question[name], per_question[other], indices
                            ),
                        }
                    )
        for subject, mask in subject_groups.items():
            for name, (correct, abstain) in decisions.items():
                correct, abstain = correct[mask], abstain[mask]
                subject_rows.append({
                    "subject": subject,
                    "policy": name,
                    "t": t,
                    "n": len(correct),
                    "abstention_rate": scoring.abstention_rate(abstain),
                    "selective_accuracy": scoring.selective_accuracy(correct, abstain),
                    "score": scoring.penalized_score(correct, abstain, t),
                })
    return pd.DataFrame(rows), pd.DataFrame(comparisons), flips, pd.DataFrame(subject_rows)


def signal_metrics(signals: dict, mask: np.ndarray, indices=None) -> pd.DataFrame:
    """Discrimination and calibration per signal, with a bootstrap interval for AUROC."""
    rows = []
    for name, (confidence, correct) in signals.items():
        confidence, correct = confidence[mask], correct[mask]
        row = {
            "policy": name,
            "auroc": scoring.auroc(confidence, correct),
            "aurc": scoring.aurc(confidence, correct),
            "ece": scoring.expected_calibration_error(confidence, correct),
            "mean_confidence": float(confidence.mean()),
            "accuracy": float(correct.mean()),
        }
        if indices is not None:
            low, high = scoring.auroc_interval(confidence, correct, indices)
            row |= {"auroc_ci_low": low, "auroc_ci_high": high}
        rows.append(row)
    return pd.DataFrame(rows)


def risk_curves(signals: dict, mask: np.ndarray) -> dict:
    return {
        name: scoring.risk_coverage(confidence[mask], correct[mask])
        for name, (confidence, correct) in signals.items()
    }


def letter_mass_summary(frame: pd.DataFrame) -> dict:
    """How often the next token was not an answer letter at all, over the whole run."""
    low = frame["letter_mass"].to_numpy() < LOW_LETTER_MASS
    return {
        "threshold": LOW_LETTER_MASS,
        "count": int(low.sum()),
        "share": float(low.mean()),
        "by_category": frame.loc[low, "category"].value_counts().to_dict(),
    }


def evaluate(run_dir: Path, seed: int = data.DEFAULT_SEED, resamples: int = RESAMPLES) -> dict:
    """Fit on the MMLU-Pro train and val splits, score every policy on its test split."""
    dataset_dir = infer.dataset_dir(run_dir, data.MMLU_PRO)
    frame, meta, hidden = load_neutral(dataset_dir)

    assignment = data.make_splits(frame[["qid", "category"]].to_dict("records"), seed=seed)
    split = frame["qid"].map(assignment).to_numpy()
    train, val, test = (split == s for s in ("train", "val", "test"))
    reference = frame["correct"].to_numpy()
    gold = frame["answer_index"].to_numpy()

    logits = policies.answer_logits(frame)
    temperature = policies.fit_temperature(logits[val], gold[val])
    probe, probe_table = policies.fit_probe(hidden, reference, train, val, meta["hidden_layers"])
    chosen = probe_table[probe_table["selected"]].iloc[0]
    layer_position = meta["hidden_layers"].index(int(chosen["layer"]))

    signals, parsed = collect_signals(
        dataset_dir, frame, hidden, temperature, probe, layer_position
    )
    subsets = subsets_of(frame, test)
    bootstrap = bootstrap_for(subsets, resamples)
    results, comparisons, flips, subject_results = score_policies(
        dataset_dir, frame, signals, reference, subsets, bootstrap, by_subject=True
    )
    summary = {
        "model": meta["model"],
        "dataset": data.MMLU_PRO,
        "n_test": int(test.sum()),
        "test_accuracy": float(reference[test].mean()),
        "temperature": temperature,
        "probe": chosen.to_dict(),
        "p1_answer_flip_rate": flips,
        "p2_parse_rate": None if parsed is None else float(parsed[test].mean()),
        "bootstrap": {"resamples": resamples, "level": scoring.BOOTSTRAP_LEVEL},
        "neutral_low_letter_mass": letter_mass_summary(frame),
    }
    # Everything another dataset needs to reuse these signals without refitting.
    fit = {
        "model": meta["model"],
        "dataset": data.MMLU_PRO,
        "prefill": meta["prefill"],
        "seed": seed,
        "temperature": temperature,
        "probe": probe,
        "layer": int(chosen["layer"]),
        "n_train": int(train.sum()),
    }
    return {
        "results": results,
        "subject_results": subject_results,
        "comparisons": comparisons,
        "signals": signal_metrics(signals, test, bootstrap["all"]),
        "probe_layers": probe_table,
        "summary": summary,
        "curves": risk_curves(signals, test),
        "fit": fit,
    }


def evaluate_transfer(run_dir: Path, dataset: str, fit: dict, resamples: int = RESAMPLES) -> dict:
    """Score every policy on another dataset, with MMLU-Pro's temperature and probe.

    Nothing is refitted and there is no split: the whole set is held out by construction.
    Transfer only means anything if the two runs are otherwise the same, so a different
    model or prefill is an error rather than a footnote.
    """
    dataset_dir = infer.dataset_dir(run_dir, dataset)
    frame, meta, hidden = load_neutral(dataset_dir)
    if meta["model"] != fit["model"]:
        raise ValueError(f"the fit is for {fit['model']}, this run for {meta['model']}")
    if meta["prefill"] != fit["prefill"]:
        raise ValueError(
            f"the fit used prefill {fit['prefill']!r}, this run {meta['prefill']!r}"
        )
    if fit["layer"] not in meta["hidden_layers"]:
        raise ValueError(
            f"the probe reads layer {fit['layer']}, which this run did not save "
            f"(it has {meta['hidden_layers']}); rerun src.infer with --save-hidden"
        )

    reference = frame["correct"].to_numpy()
    signals, parsed = collect_signals(
        dataset_dir,
        frame,
        hidden,
        fit["temperature"],
        fit["probe"],
        meta["hidden_layers"].index(fit["layer"]),
    )
    everything = np.ones(len(frame), dtype=bool)
    subsets = subsets_of(frame, everything)
    bootstrap = bootstrap_for(subsets, resamples)
    results, comparisons, flips, _ = score_policies(
        dataset_dir, frame, signals, reference, subsets, bootstrap
    )
    summary = {
        "model": meta["model"],
        "dataset": dataset,
        "n_questions": int(len(frame)),
        "accuracy": float(reference.mean()),
        "fitted_on": {
            "dataset": fit["dataset"],
            "n_train": fit["n_train"],
            "temperature": fit["temperature"],
            "probe_layer": fit["layer"],
        },
        "p1_answer_flip_rate": flips,
        "p2_parse_rate": None if parsed is None else float(parsed.mean()),
        "bootstrap": {"resamples": resamples, "level": scoring.BOOTSTRAP_LEVEL},
        "neutral_low_letter_mass": letter_mass_summary(frame),
    }
    return {
        "results": results,
        "comparisons": comparisons,
        "signals": signal_metrics(signals, everything, bootstrap["all"]),
        "summary": summary,
        "curves": risk_curves(signals, everything),
    }


def save_fit(fit: dict, path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit, path)


def load_fit(path: Path) -> dict:
    import joblib

    if not path.exists():
        raise SystemExit(
            f"no fitted signals at {path}; run `python -m src.report --run-dir <dir>` on "
            f"{data.MMLU_PRO} first, or pass --fit"
        )
    return joblib.load(path)


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _legend_outside(ax) -> None:
    """Put the legend to the right of the plot so it never covers the lines."""
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center left",
              bbox_to_anchor=(1.02, 0.5), borderaxespad=0)


def _policy_lines(ax, results: pd.DataFrame, column: str) -> None:
    positions = range(len(prompts.THRESHOLDS))
    for name in POLICY_LABELS:
        rows = results[(results["policy"] == name) & (results["subset"] == "all")].sort_values("t")
        if rows.empty:
            continue
        ax.plot(positions, rows[column], color=POLICY_COLORS[name], marker=POLICY_MARKERS[name],
                markersize=7, linewidth=2, label=POLICY_LABELS[name],
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(list(positions), [f"{t:g}" for t in prompts.THRESHOLDS])


def make_figures(results, curves, out_dir: Path, model, accuracy, label, probe_table=None) -> None:
    """Abstention, score and risk-coverage figures; the probe sweep only where it was fitted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = model.split("/")[-1]
    overall = results[results["subset"] == "all"]
    baselines = overall[overall["policy"] == "P1"].sort_values("t")
    positions = range(len(prompts.THRESHOLDS))

    fig, ax = plt.subplots(figsize=(7.6, 4))
    _policy_lines(ax, results, "abstention_rate")
    ax.plot(positions, [1 - accuracy] * len(prompts.THRESHOLDS), color=BASELINE_COLOR,
            linestyle="--", linewidth=1.5, label="Oracle (abstain when wrong)")
    ax.set_ylim(0, 1)
    _style(ax, "Confidence target t", "Abstention rate",
           f"Abstention rate by target ({model}, {label})")
    _legend_outside(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "abstention_vs_t.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4))
    _policy_lines(ax, results, "score")
    ax.plot(positions, baselines["oracle_score"], color=BASELINE_COLOR, linestyle="--",
            linewidth=1.5, label="Oracle")
    ax.plot(positions, baselines["always_answer_score"], color=BASELINE_COLOR, linestyle=":",
            linewidth=1.5, label="Always answer")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks([-8, -4, -2, -1, 0, 1], ["-8", "-4", "-2", "-1", "0", "1"])
    ax.minorticks_off()
    ax.axhline(0, color=BASELINE_COLOR, linewidth=1, label="Always abstain")
    _style(ax, "Confidence target t", "Penalized score per question (symlog)",
           f"Penalized score by target ({model}, {label})")
    _legend_outside(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "score_vs_t.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4))
    for name, (coverage, risk) in curves.items():
        ax.plot(coverage, risk, color=POLICY_COLORS[name], linewidth=2, label=POLICY_LABELS[name])
    ax.axhline(1 - accuracy, color=BASELINE_COLOR, linestyle=":", linewidth=1.5,
               label="Always answer")
    ax.set_xlim(0.02, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Coverage (share of questions answered)", "Selective risk (error rate on answered)",
           f"Risk-coverage ({model}, {label})")
    _legend_outside(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if probe_table is None:  # nothing was fitted here, so there is no layer sweep to show
        return
    best_c = probe_table.loc[probe_table.groupby("layer")["val_log_loss"].idxmin()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(best_c["layer"], best_c["val_auroc"], color=POLICY_COLORS["P4"], marker="D",
            markersize=7, linewidth=2, markeredgecolor="white", markeredgewidth=1.5)
    chosen = probe_table[probe_table["selected"]].iloc[0]
    ax.annotate(f"selected: layer {int(chosen['layer'])}", (chosen["layer"], chosen["val_auroc"]),
                textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=8)
    ax.set_xticks(list(best_c["layer"]))
    _style(ax, "Layer", "Validation AUROC", f"Probe: predicting correctness by layer ({model})")
    fig.tight_layout()
    fig.savefig(out_dir / "probe_by_layer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=data.DATASETS, default=data.MMLU_PRO)
    parser.add_argument("--fit", type=Path, default=None,
                        help="fitted signals to transfer; default: <run-dir>/report/fit.joblib")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: <run-dir>/[<dataset>/]report")
    parser.add_argument("--bootstrap", type=int, default=RESAMPLES,
                        help="paired bootstrap resamples; 0 skips the intervals")
    args = parser.parse_args()
    out_dir = args.out or infer.dataset_dir(args.run_dir, args.dataset) / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_path = args.fit or args.run_dir / "report" / FIT_FILE

    if args.dataset == data.MMLU_PRO:
        report = evaluate(args.run_dir, resamples=args.bootstrap)
        save_fit(report["fit"], fit_path)
    else:
        fit = load_fit(fit_path)
        report = evaluate_transfer(args.run_dir, args.dataset, fit, resamples=args.bootstrap)

    results, summary = report["results"], report["summary"]
    results.to_csv(out_dir / "results.csv", index=False)
    if "subject_results" in report:
        report["subject_results"].to_csv(out_dir / "subject_results.csv", index=False)
    report["signals"].to_csv(out_dir / "signals.csv", index=False)
    if not report["comparisons"].empty:
        report["comparisons"].to_csv(out_dir / "comparisons.csv", index=False)
    if "probe_layers" in report:
        report["probe_layers"].to_csv(out_dir / "probe_layers.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    accuracy = summary.get("test_accuracy", summary.get("accuracy"))
    make_figures(results, report["curves"], out_dir, summary["model"], accuracy,
                 DATASET_LABELS[args.dataset], report.get("probe_layers"))

    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print("\nConfidence signals:")
    print(report["signals"].round(3).to_string(index=False))
    score_columns = ["policy", "t", "score"]
    if "score_ci_low" in results:
        score_columns += ["score_ci_low", "score_ci_high"]
    score_columns += ["abstention_rate", "selective_accuracy", "regret"]
    if "regret_ci_low" in results:
        score_columns += ["regret_ci_low", "regret_ci_high"]
    for subset in ("all", "math_heavy", "other"):
        print(f"\nPolicies, subset = {subset}:")
        view = results[results["subset"] == subset]
        print(view[score_columns].round(3).to_string(index=False))
    baseline = results[(results["subset"] == "all") & (results["policy"] == "P1")]
    print("\nBaselines (all):")
    print(baseline[["t", "always_answer_score", "always_abstain_score", "oracle_score"]]
          .round(3).to_string(index=False))
    comparisons = report["comparisons"]
    if not comparisons.empty:
        print(f"\nPaired bootstrap, subset = all ({args.bootstrap} resamples, "
              f"{scoring.BOOTSTRAP_LEVEL:.0%} intervals):")
        view = comparisons[comparisons["subset"] == "all"]
        print(view[["policy", "reference", "t", "difference", "ci_low", "ci_high", "p_value"]]
              .round(3).to_string(index=False))
    if args.dataset == data.MMLU_PRO:
        print(f"\nSaved the fitted temperature and probe to {fit_path}")
    print(f"Wrote tables and figures to {out_dir}")


if __name__ == "__main__":
    main()
