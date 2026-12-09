# Wearable activity generalization

This project tests how a simple wearable activity classifier generalizes to people
who were not used to fit it. It compares random-window validation with
participant-grouped validation, then repeats the grouped experiment after removing
all gyroscope information and refitting the complete model pipeline.

Across 21 development participants, logistic regression scored **0.869 mean fold macro-F1** with random windows and **0.799** with entire participants held out. On those same grouped folds, a random forest scored **0.828**. Zeroing the gyroscope at validation time reduced the fitted logistic model’s score to **0.725**.

![Paired participant macro-F1 scores](results/participant_scores.svg)

## Dataset and split policy

The experiments use the [UCI Human Activity Recognition Using Smartphones
dataset](https://doi.org/10.24432/C54S4K):

> Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
> *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine
> Learning Repository. https://doi.org/10.24432/C54S4K

The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not redistributed
in this repository. Download `UCI HAR Dataset.zip` from the
[official UCI page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
and extract it so the local path is `data/uci/UCI HAR Dataset`.

The loader uses six inertial channels in this fixed order:

1. `total_acc_x`, `total_acc_y`, `total_acc_z`
2. `body_gyro_x`, `body_gyro_y`, `body_gyro_z`

The verified official split contains 7,352 training windows from 21 participants
and 2,947 test windows from nine different participants. Each window contains 128
readings. The six activities are walking, walking upstairs, walking downstairs,
sitting, standing, and laying.

**All development results below use the official training split only.** The nine
official test participants are reserved for a future, one-time final evaluation;
they were not used to create folds, fit preprocessing, tune a model, select a
sensor condition, or produce the reported scores.

## Method

- Features: each channel's window mean and population standard deviation (12
  features).
- Model: `StandardScaler` followed by logistic regression with `max_iter=2000`.
- Leakage control: the scaler and classifier are fitted independently inside
  every fold using that fold's training windows only.
- Seed: `20261203`.
- Validation: five stratified random-window folds and five stratified
  participant-grouped folds.
- Sensor comparison: the full-sensor and accelerometer-only conditions share the
  exact same grouped fold assignments. For accelerometer-only models, all three
  gyroscope signals are zeroed before feature extraction, and a fresh scaler and
  classifier are fitted for every fold.
- Metric: macro-F1, saved with every OOF prediction and fold assignment.

Random-window folds can contain overlapping source readings and observations from
the same participant on both sides of a fold because the UCI windows overlap by
50%. Grouped validation prevents participant overlap and is the relevant estimate
for the stated unseen-participant question.

## Measured development results

### Validation scheme

| Training-only scheme | Mean fold macro-F1 | Population SD |
| --- | ---: | ---: |
| Random windows | 0.8686 | 0.0091 |
| Participant-grouped | 0.7992 | 0.0524 |

The random-window estimate is 0.0694 higher. This is consistent with leakage from
participant identity and/or overlapping windows, but this experiment does not
separate those two mechanisms.

### Gyroscope ablation on identical grouped folds

| Condition | Mean fold macro-F1 | Population SD |
| --- | ---: | ---: |
| Full sensors | 0.7992 | 0.0524 |
| Accelerometer only, independently refitted | 0.8036 | 0.0549 |

The paired accelerometer-minus-full fold differences were `+0.0118`, `+0.0116`,
`+0.0282`, `-0.0076`, and `-0.0221`; their mean was `+0.0044`. Three folds
improved and two worsened, so the result does not support a uniform advantage from
removing the gyroscope.

Across the 21 participant-level OOF scores, accelerometer-only improved 11
participants and worsened 10. The equal-participant mean difference was `+0.0060`
and the median was `+0.0007`. These descriptive participant summaries are not an
inferential significance test.


## Model comparison on unseen participants

Five grouped folds per seed, using only the 21 development participants. Each entry is mean fold macro-F1. The forest uses 100 trees and the same 12 features as logistic regression. For the outage simulation the fitted logistic model receives zero gyroscope readings during validation.

| Seed | Majority | Logistic | Forest | Logistic with gyro outage |
|---|---:|---:|---:|---:|
| 20261203 | 0.0535 | 0.7992 | 0.8277 | 0.7247 |
| 20261204 | 0.0535 | 0.8159 | 0.8373 | 0.7189 |
| 20261205 | 0.0535 | 0.8252 | 0.8390 | 0.7645 |

The [class-level results](results/model_comparison.json) include one confusion matrix per model and seed (rows are actual activity IDs, columns are predictions). The first seed uses the original stratified participant folds. The other two use shuffled GroupKFold because changing the stratified splitter seed produced identical assignments on this dataset. Each result also includes a 95% percentile bootstrap interval for the equal-participant mean F1, resampling 21 people with fixed out-of-fold predictions. It excludes training uncertainty. Repeated folds reuse the same people, so their spread describes sensitivity to the split. Regenerate with `python compare_models.py "data/uci/UCI HAR Dataset" > results/model_comparison.json`.

## Reproduce the results

Python 3.12 was used for the committed run. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m unittest discover -s tests -v
python run_validation.py "data/uci/UCI HAR Dataset" results
python run_gyro_experiment.py "data/uci/UCI HAR Dataset" results
python compute_participant_scores.py results
python plot_participant_scores.py results
python compare_models.py "data/uci/UCI HAR Dataset" > results/model_comparison.json
```

To regenerate everything in a temporary directory and byte-compare it with all
committed measured artifacts:

```bash
python reproduce_results.py "data/uci/UCI HAR Dataset"
```

The verification command fails if any prediction, assignment, score, summary, or
plot differs. Expected outputs are:

| Artifact | Contents |
| --- | --- |
| `results/oof_predictions.csv` | Random and grouped baseline OOF rows |
| `results/fold_scores.csv` | Baseline fold macro-F1 values |
| `results/validation_summary.json` | Baseline configuration and aggregate scores |
| `results/gyro_condition_oof_predictions.csv` | Paired grouped OOF rows for both sensor conditions |
| `results/gyro_condition_fold_scores.csv` | Paired fold scores and differences |
| `results/gyro_condition_summary.json` | Sensor experiment configuration and aggregates |
| `results/participant_scores.csv` | Paired participant macro-F1 values |
| `results/participant_scores.svg` | Reproducible participant visualization |
| `results/model_comparison.json` | Scores, confusion matrices and participant bootstrap intervals for four conditions across three grouped splits |

## Limitations

- The original split comparison used one configuration. The later comparison evaluated logistic regression and a random forest on three grouped fold configurations using the same 21 people and 12 window features.
- The 95% bootstrap intervals describe variability in the equal-participant mean when resampling people with fixed out-of-fold predictions. They exclude uncertainty from retraining. The experiments used fixed model settings and did not assess calibration or paired significance.
- The small mean gyroscope-ablation difference is mixed across folds and
  participants and should not be presented as evidence that gyroscopes are
  generally unhelpful.
- Participant-level means weight people equally, while fold means weight folds
  equally; neither is the reserved official-test estimate.
- The official test participants remain untouched. Any later final evaluation
  should be run once, after the analysis and model choices are frozen, and reported
  separately from these development results.
