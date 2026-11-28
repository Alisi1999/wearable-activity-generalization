# wearable-activity-generalization
Evaluating wearable activity recognition on unseen participants using accelerometer and gyroscope data

## Planned validation

Use the same 7,352 official training windows from 21 participants for both five-fold comparisons. Keep the nine official test participants reserved for final evaluation.

- **Random windows.** Shuffle windows with a fixed seed and stratify by activity. A participant can contribute windows to both training and validation.
- **Grouped by participant.** Assign each participant to one validation fold. Fit each fold's model using only the other participants. This estimates performance on an unseen person.

Use the same features and logistic regression settings in both comparisons. Fit the scaler on each fold's training windows. Save fold assignments and out-of-fold predictions, then report mean and standard deviation of fold macro-F1 and grouped scores by participant.

Adjacent UCI HAR windows overlap by 50% (64 of 128 readings). Random splitting can therefore put shared readings on both sides of a split, as well as repeated observations from the same person. A difference between scores alone cannot distinguish these two effects. [UCI dataset description](https://doi.org/10.24432/C54S4K)
