
# Gender Fairness in Biography-Based Profession Classification

## Research Objective
This project investigates gender fairness in biography-based profession
classification using fairness-aware learning and pronoun-based
counterfactual evaluation.

## Dataset
Bias in Bios dataset (LabHC/bias_in_bios).

## Methodology
- Encoder: DistilBERT (frozen)
- Embedding dimension: 768
- Target: Physician vs. all other professions
- Sensitive attribute: Gender
- Baseline: Logistic Regression
- GSR: GridSearch with Demographic Parity
- EGR: Exponentiated Gradient
- Adversarial: Adversarial learning with gradient reversal

## Completed Experiments

| Experiment | Status |
|---|---|
| Embedding generation | Completed |
| Baseline training | Completed |
| GSR training | Completed |
| Baseline counterfactual evaluation | Completed |
| GSR counterfactual evaluation | Completed |
| EGR training | Pending |
| Adversarial training | Pending |
| EGR counterfactual evaluation | Pending |
| Adversarial counterfactual evaluation | Pending |

## Counterfactual Results

Evaluation on 10,000 pronoun-based counterfactual pairs:

| Model | Consistency | Flip Rate |
|---|---:|---:|
| Baseline | 98.69% | 1.31% |
| GSR | 98.69% | 1.31% |

These are newly completed Level 3 evaluations using the saved
Level 3 Baseline and GSR checkpoints.

## Important Research Notes
Previously recorded EGR and Adversarial classification metrics are
historical results and have not yet been newly reproduced with
verified Level 3 checkpoints.

Earlier counterfactual results generated using Level 2 checkpoints
must not be interpreted as Level 3 results.

## Storage
Large embeddings, datasets and model checkpoints are retained
separately in Google Drive and are not included in this repository.

## Reproducibility
Experiment configurations, evaluation scripts and additional
results will be documented as the project progresses.
