# wearable-activity-generalization
Evaluating wearable activity recognition on unseen participants using accelerometer and gyroscope data

## Verified dataset split

Running `python inspect_data.py "UCI HAR Dataset"` against the UCI HAR archive produced:

```text
Channels: total_acc_x, total_acc_y, total_acc_z, body_gyro_x, body_gyro_y, body_gyro_z
train (7352, 128, 6) participants: 21
Activities: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING
test (2947, 128, 6) participants: 9
Activities: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING
Shared participant IDs: []
```

This structural inspection was verified on 2026-12-02. The official test participants remain reserved: they are not used to create folds, fit preprocessing, tune models, or select experiments.

## Planned validation

Use the same 7,352 official training windows from 21 participants for both five-fold comparisons. Keep the nine official test participants reserved for final evaluation.

- **Random windows.** Shuffle windows with a fixed seed and stratify by activity. A participant can contribute windows to both training and validation.
- **Grouped by participant.** Assign each participant to one validation fold. Fit each fold's model using only the other participants. This estimates performance on an unseen person.

Use the same features and logistic regression settings in both comparisons. Fit the scaler on each fold's training windows. Save fold assignments and out-of-fold predictions, then report mean and standard deviation of fold macro-F1 and grouped scores by participant.

Adjacent UCI HAR windows overlap by 50% (64 of 128 readings). Random splitting can therefore put shared readings on both sides of a split, as well as repeated observations from the same person. A difference between scores alone cannot distinguish these two effects. [UCI dataset description](https://doi.org/10.24432/C54S4K)

## Planned gyroscope study

Use identical participant-grouped development folds and validation windows for all three conditions. Summarize each available axis by its mean and standard deviation.

| Condition | Training | Validation | Question |
| --- | --- | --- | --- |
| Both sensors | Accelerometer and gyroscope | Both sensors intact | How well does the full model perform? |
| Gyroscope outage | Reuse the full model and its fitted scaler | Set all three gyro signals to zero before feature extraction | How does the trained model handle a device that returns zeros? |
| Accelerometer only | Refit the scaler and model using only acceleration | Acceleration only | How well can a model designed for one sensor perform? |

Keep accelerometer readings intact in every condition. Zeroing a gyro signal makes both its window mean and standard deviation zero before scaling. Inspect their intact distributions before interpreting any score change.

Save validation predictions for each condition. Report macro-F1 and the paired difference from the full model on each fold. Keep the official test participants reserved throughout this study.
