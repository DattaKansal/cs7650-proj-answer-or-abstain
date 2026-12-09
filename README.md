# Answer or Abstain? Do Small LLMs Follow Confidence Targets?

CS 7650 (Fall 2026) course project, Georgia Tech.

## Overview

Under a confidence-target scoring rule (Kalai et al., 2025), a correct answer earns 1 point,
"I don't know" earns 0, and a wrong answer costs t/(1-t) points, so answering only pays off
when the model is more than t confident. We test whether small open LLMs follow this rule
on multiple-choice questions, and whether signals inside the model can implement it when
prompting alone does not.

We compare abstention policies:

- **P1, prompt-only:** the rule is stated and the model chooses an answer or "I don't know".
- **P2, verbalized confidence:** the model states a confidence and we threshold it at t.
- **P3 / P3b, answer probability:** we threshold the top answer-letter probability, raw and
  after temperature scaling.
- **P4, probe:** a logistic-regression probe on hidden states predicts correctness.

Each policy is scored at t in {0, 0.5, 0.75, 0.9} against always-answer, random-abstention
and oracle baselines, using penalized score, abstention rate, selective accuracy and regret.
Scores, regret and AUROC carry bootstrap intervals, and every policy is tested against
answering everything and against P1 on the same resampled questions: a wrong answer costs up
to 9 points at t = 0.9, so point estimates alone cannot separate two policies.

Models: Qwen3-1.7B, 4B, 8B and Llama-3.1-8B-Instruct. Data: MMLU-Pro (primary) and GPQA
Diamond (out-of-distribution). GPQA ships its correct answer in its own column, so the
options are shuffled per question with a permutation keyed on the question index, and the
handful of questions that repeat a distractor verbatim keep one copy of it.

## Setup

```bash
pip install -r requirements.txt
```

A Hugging Face account is needed. Llama-3.1-8B-Instruct and GPQA Diamond are gated, so accept
their terms on the Hub and log in:

```bash
huggingface-cli login
```

## How to run

Inference needs a CUDA GPU. The easiest route is `notebooks/colab_runs.ipynb` in Google
Colab, which runs every step below in order. From a shell:

```bash
# Unit tests (CPU only)
python -m pytest -q

# Neutral prompt: baseline answers, answer-letter logits (P3) and hidden states (P4)
python -m src.infer --model Qwen/Qwen3-1.7B --prompt neutral --save-hidden

# P1: one pass per confidence target
for t in 0 0.5 0.75 0.9; do python -m src.infer --model Qwen/Qwen3-1.7B --prompt p1 --t $t; done

# P2: verbalized confidence (optional)
python -m src.generate --model Qwen/Qwen3-1.7B

# Fit P3b and P4, score every policy on the test split, write tables and figures,
# and save the fitted temperature and probe to <run-dir>/report/fit.joblib
python -m src.report --run-dir outputs/Qwen__Qwen3-1.7B
```

The same passes run on GPQA Diamond, the out-of-distribution set, with `--dataset
gpqa_diamond`; those runs are written to `outputs/<model>/gpqa_diamond/` and leave the
MMLU-Pro runs alone:

```bash
python -m src.data --dataset gpqa_diamond    # check the loader; GPQA is scored whole, unsplit
python -m src.infer --model Qwen/Qwen3-1.7B --prompt neutral --save-hidden --dataset gpqa_diamond
for t in 0 0.5 0.75 0.9; do
  python -m src.infer --model Qwen/Qwen3-1.7B --prompt p1 --t $t --dataset gpqa_diamond
done
python -m src.generate --model Qwen/Qwen3-1.7B --dataset gpqa_diamond   # P2, optional
```

Scoring those runs reuses what MMLU-Pro fitted, so run the MMLU-Pro report first and then:

```bash
python -m src.report --run-dir outputs/Qwen__Qwen3-1.7B --dataset gpqa_diamond
```

P1 and P2 need nothing fitted and transfer as they are; P3b reuses the stored temperature and
P4 the stored probe, read from the layer it was selected on. Nothing is refitted, which is
the point of the out-of-distribution condition, so the whole set is scored rather than a
held-out split, and the pass refuses to run if the fit came from a different model or
prefill. Output goes to `outputs/<model>/gpqa_diamond/report/`.

Add `--limit 200` to an inference command for a quick pilot. Runs are resumable: rerunning a
command skips chunks that are already written.

Datasets, model outputs, hidden states and reports are written to `data/` and `outputs/`,
which are not committed.

## Results

`results/` holds a snapshot of the report output for Qwen3-1.7B, Qwen3-4B, Qwen3-8B and
Llama-3.1-8B-Instruct on the MMLU-Pro test split (2,407 questions):

| File | Contents |
|---|---|
| `results.csv` | One row per policy, confidence target and subject group (`all`, `math_heavy`, `other`): penalized score and regret with their bootstrap intervals, abstention rate, selective accuracy, baselines and oracle score |
| `subject_results.csv` | MMLU-Pro test results per subject, policy and confidence target: question count, abstention rate, accuracy on answered questions (blank when all abstain) and mean penalized score |
| `comparisons.csv` | Paired bootstrap of each policy against answering everything and against P1: score difference, interval and two-sided p-value |
| `signals.csv` | Per confidence signal: AUROC with its bootstrap interval, AURC, expected calibration error, mean confidence, accuracy |
| `summary.json` | Test accuracy, fitted temperature, selected probe layer, P1 answer-flip rates, P2 parse rate |
| `probe_layers.csv` | Probe validation and train metrics for every layer and regularization strength |
| `*.png` | Abstention rate and penalized score by target, risk-coverage curves, probe AUROC by layer |

GPQA Diamond reports have the same shape under `<model>/gpqa_diamond/`, minus
`probe_layers.csv` and `probe_by_layer.png`: the probe is fitted on MMLU-Pro, not there.
Their `summary.json` records the temperature, probe layer and training size it inherited
under `fitted_on`.

These files are copied from `outputs/<model>/report/` after a run, by section 7 of
`notebooks/colab_runs.ipynb`. Rerunning `python -m src.report` needs the model outputs and
hidden states, which are not committed, so it has to happen where the runs live. `--bootstrap 0` skips the resampling when iterating on a run.

### Subject-level findings on MMLU-Pro

The subject tables cover 14 subjects and 2,407 held-out questions per model.
At the 90% confidence target, a wrong answer costs nine points. The hidden-state
probe (P4) earned a positive mean score for every model while answering only
1.1% to 6.5% of questions. The prompt-only policy (P1) scored below zero for
every model.

| Model | P1 abstention | P1 score per question | P4 abstention | P4 score per question | Lowest-scoring P1 subject |
|---|---:|---:|---:|---:|---|
| Qwen3-1.7B | 22.4% | −4.355 | 98.9% | +0.007 | Law (−6.695) |
| Qwen3-4B | 4.4% | −4.399 | 93.5% | +0.048 | Law (−6.423) |
| Qwen3-8B | 3.5% | −4.191 | 93.7% | +0.050 | Law (−5.923) |
| Llama-3.1-8B-Instruct | 0.4% | −5.078 | 93.7% | +0.026 | Math (−6.541) |

Law was the lowest-scoring P1 subject for all three Qwen3 models. Law, math,
and physics together accounted for 35% to 39% of net points lost under P1
across the Qwen3 models, including 37% for Qwen3-4B. These shares weight each
subject's mean score by its question count.

All three Qwen3 probes abstained on every law question. The Llama probe
answered three of 220 law questions and got all three right. It earned small
positive scores in math and chemistry, its two lowest-scoring P1 subjects,
and lost points in philosophy (−0.150) and economics (−0.101).

The Qwen3-8B probe scored above zero in 13 of 14 subjects and earned zero
in law. The Qwen3-1.7B probe abstained on every question in 10 of 14 subjects.
These subject-level scores are descriptive point estimates.

Across the full test split, P4 improved the mean score over P1 by 4.36 points
for Qwen3-1.7B (95% paired bootstrap interval 4.18 to 4.54), 4.45 for Qwen3-4B
(4.25 to 4.65), 4.24 for Qwen3-8B (4.04 to 4.44), and 5.10 for
Llama-3.1-8B-Instruct (4.91 to 5.30).

### Leave-one-subject-out analysis on MMLU-Pro

For each subject, refit the calibrated answer probability (P3b) and the hidden-state
probe (P4) with all questions from that subject removed from training and validation.
This exclusion applies to temperature calibration, probe training, and layer and
regularization selection. Compare the refit with the original all-subject fitting
procedure on the same questions from that subject in the existing MMLU-Pro test split.
The test questions never enter either fit.

Use the saved model folders from Drive. Each needs its MMLU-Pro `neutral/` folder
with `meta.json`, `part-*.parquet`, and matching `hidden-*.npy` chunks. The analysis
fits on CPU and uses only these files, so there is no new model inference.

```bash
# Run just the Qwen3-4B law fold
python -m src.loso --run-dir outputs/Qwen__Qwen3-4B --subject law \
  --out outputs/loso_law.csv

# Run the full set of 56 folds (14 subjects per model)
python -m src.loso --run-dir \
  outputs/Qwen__Qwen3-1.7B outputs/Qwen__Qwen3-4B outputs/Qwen__Qwen3-8B \
  outputs/meta-llama__Llama-3.1-8B-Instruct --out outputs/loso_results.csv
```

The CSV records one row per model, subject, policy, and confidence target, with test
and fit sizes, fitted parameters, AUROC, penalized score, abstention rate, and
accuracy on answered questions. Deltas are the held-out fit minus the all-subject fit.
Score differences have paired 95% bootstrap intervals over questions within each
subject, conditional on the fitted policies. AUROC is independent of the confidence
target and repeats across a fold's thresholds. Accuracy is blank when the policy
abstains on every question. Use `--bootstrap 0` to skip the intervals.
