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

`results/` holds a snapshot of the report output for each model run so far, on the MMLU-Pro
test split (2,407 questions):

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
hidden states, which are not committed, so it has to happen where the runs live. The
snapshots here predate the bootstrap: they carry no intervals and no `comparisons.csv` until
the reports are rerun. `--bootstrap 0` skips the resampling when iterating on a run.

### Subject-level findings on MMLU-Pro

The subject tables cover 14 subjects and 2,407 held-out questions per model.
At the 90% confidence target, a wrong answer costs nine points. The
hidden-state probe (P4) abstained much more often than the prompt-only
policy (P1), bringing the mean penalized score slightly above zero for both models.

| Model | P1 abstention | P1 score per question | P4 abstention | P4 score per question |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 22.4% | −4.355 | 98.9% | +0.007 |
| Qwen3-4B | 4.4% | −4.399 | 93.5% | +0.048 |

Law had the lowest prompt-only score per question for both models (−6.695
for 1.7B and −6.423 for 4B). For 4B, law, math, and physics together accounted
for 37% of the total net points lost under P1. This share weights each
subject's mean score by its question count. The probe abstained on every
law question for both models, earning zero points in that subject. On 4B
math and physics questions, it earned +0.026 and +0.015 points per question,
respectively.

Across the full 4B test split, the probe improved the score by 4.45 points
per question over P1 at this target (95% paired bootstrap interval: 4.25 to
4.65). The subject-specific scores are descriptive point estimates.
