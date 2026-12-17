# Gender Fairness in Biography-Based Profession Classification

## Project Overview

This project investigates gender fairness in biography-based profession classification using fairness-aware learning and pronoun-based counterfactual evaluation.

The classification task is binary:

- **Positive class:** Physician (`profession == 19`)
- **Negative class:** All other professions
- **Sensitive attribute:** Gender (male/female)
- **Text encoder:** `distilbert-base-uncased` (frozen)
- **Embedding dimension:** 768

The project compares a baseline classifier with three fairness-aware approaches: Grid Search Reduction (GSR), Exponentiated Gradient Reduction (EGR), and an adversarial learning model.

## Dataset and Experimental Setup

- **Dataset:** Bias in Bios (`LabHC/bias_in_bios`)
- **Training examples:** 257,478
- **Development examples:** 39,642
- **Test examples:** 99,069
- **Embedding generation:** Frozen DistilBERT encoder with attention-mask mean pooling
- **Maximum sequence length:** 160
- **Embedding batch size:** 64

The dataset and large generated embedding files are not included in this repository. Refer to the dataset's original source and applicable terms for access.

## Models

1. **Baseline:** Logistic Regression with class balancing.
2. **GSR:** Fairlearn GridSearch using Demographic Parity as the fairness constraint.
3. **EGR:** Fairlearn ExponentiatedGradient using Demographic Parity as the fairness constraint.
4. **Adversarial:** Neural classifier trained with an adversarial gender-prediction objective and gradient reversal.

## Final Test Results

The following table contains the final test-set metrics supplied with this project.

| Model | Accuracy | Balanced Accuracy | SPD | DI | EOD |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9253 | 0.9271 | 0.0040 | 0.9760 | 0.0186 |
| GSR | 0.9253 | 0.9273 | 0.0033 | 0.9803 | 0.0178 |
| EGR | 0.9252 | 0.9274 | 0.0023 | 0.9860 | 0.0169 |
| Adversarial | 0.9198 | 0.9352 | 0.0105 | 0.9418 | 0.0072 |

### Results Interpretation

- **Accuracy:** Baseline and GSR have the highest reported accuracy (0.9253).
- **Balanced accuracy:** The Adversarial model has the highest reported balanced accuracy (0.9352).
- **Statistical Parity Difference (SPD):** EGR has the smallest reported SPD (0.0023).
- **Disparate Impact (DI):** EGR has the highest reported DI (0.9860).
- **Equal Opportunity Difference (EOD):** The Adversarial model has the smallest reported EOD (0.0072).

No single model performs best on every metric. The results show a trade-off between predictive performance and different fairness measures. Interpret fairness metrics using the group ordering and sign conventions defined by the evaluation implementation.

## Counterfactual Evaluation

Pronoun-based counterfactual evaluation was performed on 10,000 paired examples for the verified Level 3 Baseline and GSR checkpoints.

| Model | Pairs | Prediction Changes | Consistency | Flip Rate |
|---|---:|---:|---:|---:|
| Baseline | 10,000 | 131 | 98.69% | 1.31% |
| GSR | 10,000 | 131 | 98.69% | 1.31% |

The overlap analysis found:

- Both models changed predictions on 92 pairs.
- Only Baseline changed predictions on 39 pairs.
- Only GSR changed predictions on 39 pairs.
- Neither model changed predictions on 9,830 pairs.

Although the aggregate flip rates are equal, the models do not necessarily change predictions on the same examples. These counterfactual figures are for Baseline and GSR only; this repository's supplied final-results archive does not include corresponding EGR or Adversarial counterfactual results.

## Repository Contents

```text
Gender-Fairness-LLM-Research/
├── notebooks/                 # Research notebooks
├── results/
│   ├── classification/        # Final classification metrics
│   ├── counterfactual/        # Verified counterfactual results
│   └── graphs/                # Result visualizations
├── src/                       # Source code and evaluation scripts
├── models/                    # Model documentation (not large checkpoints)
├── dataset/                   # Dataset documentation
├── docs/                      # Research notes and methodology
├── README.md
└── .gitignore
```

## Result Files

The final-results archive contains:

- `final_test_comparison.csv`
- `test_accuracy.png`
- `test_balanced_accuracy.png`
- `test_spd.png`
- `test_di.png`
- `test_eod.png`

The verified Baseline/GSR counterfactual outputs are maintained separately from the final four-model classification comparison.

## Reproducibility and Storage

Large artifacts such as raw datasets, embedding arrays (`.npy`), and model checkpoints (`.joblib`, `.pt`, `.pth`) are intentionally excluded from ordinary Git commits. They are stored separately, such as in Google Drive, and should be regenerated or retrieved according to the experiment documentation.

Do not commit access tokens, credentials, private data, or files that cannot legally be redistributed.

## Notes on Metric Definitions

The reported metrics are:

- **Accuracy:** Fraction of test predictions that are correct.
- **Balanced Accuracy:** Average recall across the two target classes.
- **SPD:** Statistical Parity Difference between the selected gender groups.
- **DI:** Disparate Impact ratio between the selected gender groups.
- **EOD:** Equal Opportunity Difference between the selected gender groups.

The exact group ordering, positive class, prediction threshold, and signed-versus-absolute convention should be taken from the evaluation code when reproducing or interpreting these metrics.

## Acknowledgements

This project uses the Bias in Bios dataset and the Hugging Face DistilBERT model. Fairness-aware experiments use Fairlearn concepts and implementations.
