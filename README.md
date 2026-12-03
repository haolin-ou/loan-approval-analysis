# Historical loan approval classification

A portfolio edition of a coursework comparison using PySpark ML: logistic regression, a depth-5 decision tree, and a multilayer perceptron with hidden layers of 12 and 6 units. The target is historical approval (Y/N), not repayment, default or an individual lending recommendation.

## Preserved work

The original notebook selects ten predictors, excludes Loan_ID and Gender from features, fills missing categories, and fits median imputation, category indexing, one-hot encoding and scaling on the training split. Logistic regression and the MLP use scaled features; the tree uses unscaled features. The saved split contains 448 training rows and 166 test rows. Removing Gender does not establish fairness or remove proxy effects.

The notebook was split from the combined coursework. Selected analytical cells are unchanged; student identifiers, original outputs and metadata were removed. Portfolio additions are provenance records, an aggregate-only historical evidence file, a metric verification script and the chart below. No fitted model binary or raw applicant data is included.

## Historical results, not newly trained results

![Historical metrics](figures/historical-balanced-accuracy.png)

| Model | Accuracy | Balanced accuracy | False positives | False negatives |
|---|---:|---:|---:|---:|
| Logistic regression | 0.801 | 0.648 | 32 | 1 |
| Decision tree | 0.777 | 0.625 | 33 | 4 |
| Multilayer perceptron | 0.771 | 0.654 | 28 | 10 |

These values were recomputed from confusion matrices already stored in the original notebook. The chart is a new rendering of those historical aggregate counts, not a new experiment. The MLP ranks first by balanced accuracy on this one split; this small difference does not establish superiority. Selecting a model on this test set requires a separate holdout for an unbiased final assessment. There are no confidence intervals, repeated-split tests, fairness audits or external validation here.

## Reproduce the verified milestone

With Python 3.11 and pandas 2.3.3:

```console
python -m pip install pandas==2.3.3
python verify_metrics.py
```

The script executes the preserved evaluation cell using a stub for Spark aggregate results. It checks all five metrics and FP/FN counts for three historical matrices, plus a synthetic all-negative case. All checks passed on Python 3.11.15. The original zero-denominator convention produces zero positive recall and balanced accuracy 0.5 for that edge case; this convention is documented rather than interpreted as model performance. No models were trained, and preprocessing and model fitting are not covered by this check.

For a complete notebook run, install `requirements.txt`, configure Java 17 via JAVA_HOME and supply an authorized `Part B - Loan Prediction Dataset.zip` beside `analysis.ipynb`. Requirements record the current local environment, not the original training environment. Run the notebook in order; on restricted Windows hosts TEMP and TMP may need a writable workspace directory. Full original-data execution has not been rerun for this release.

## Data and provenance limits

The original archive's source URL and redistribution terms have not been recovered, so it is excluded. Required CSV columns are Loan_ID, Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area and Loan_Status. The retained loader expects a trusted archive. Unknown target values are mapped to 0 by the original code and should be reviewed before applying the notebook to different data.

`provenance.json` records the original notebook hash and retained cell indices. `evidence/historical-metrics.json` identifies the saved source cell and scope; `evidence/metric-verification.json` records the new arithmetic verification. Spark and the other libraries are dependencies, not original implementations. No upstream code repository or original dependency lock was retained with this coursework. No rights to redistribute the source dataset are asserted.
