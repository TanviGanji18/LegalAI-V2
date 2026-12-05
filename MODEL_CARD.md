
# LegalAI V2 – Model Card

## Model Overview

- Model name: LegalAI
- Version: 2.0.0
- Model type: TF-IDF + Linear Support Vector Machine
- Task: Multiclass legal citation relationship classification
- Language: English
- Number of classes: 10
- Runtime: Local CPU
- Exported model artifacts: Approximately 4.59 MiB

## Model Architecture

- TF-IDF feature extraction
- 50,000 vocabulary features
- Word unigrams and bigrams
- LinearSVC classifier
- Regularization parameter C: 0.5
- Class weighting: balanced

The final model was selected using validation macro F1
after comparing classical machine learning and deep
learning architectures.

## Dataset

Legal Text Classification Dataset

Source:
https://www.kaggle.com/datasets/amohankumar/legal-text-classification-dataset

Listed dataset license: Apache 2.0.

Underlying data provenance and commercial distribution
rights must be verified before commercial publication.

## Dataset Preparation

- Original records: 24,985
- Cleaned records: 16,906
- Training records: 11,834
- Validation records: 2,536
- Test records: 2,536

Data preparation included:

- Missing text removal
- Text normalization
- Exact duplicate removal
- Isolation of conflicting text-label records
- Stratified dataset splitting
- Training-only feature fitting

Removing ambiguous records may introduce selection bias.

## Supported Classes

1. affirmed
2. applied
3. approved
4. cited
5. considered
6. discussed
7. distinguished
8. followed
9. referred to
10. related

## Validation Performance

| Metric | Value |
|---|---:|
| Accuracy | 48.62% |
| Balanced accuracy | 43.61% |
| Macro F1 | 0.4075 |
| Weighted F1 | 0.4851 |

## Held-Out Test Performance

| Metric | Value |
|---|---:|
| Test samples | 2536 |
| Correct predictions | 1198 |
| Incorrect predictions | 1338 |
| Accuracy | 47.24% |
| Balanced accuracy | 41.14% |
| Macro precision | 0.3730 |
| Macro recall | 0.4114 |
| Macro F1 | 0.3805 |
| Weighted F1 | 0.4741 |
| Majority baseline accuracy | 44.32% |

## Dataset Quality Findings

- No exact normalized text overlap across the splits.
- No shared case IDs between training and test sets.
- 863 test records had titles shared with training data.
- 1673 test records had previously unseen titles.
- Unseen-title test accuracy: 48.48%.
- Potential near-duplicate passages were identified
  during the validation quality audit.

Shared titles and text similarity do not independently
prove data leakage, but case-level independence cannot
be guaranteed.

## Intended Use

- Experimental legal text classification
- Educational machine learning projects
- Exploratory citation relationship analysis
- Local AI agent integration
- Human-reviewed research workflows

## Out-of-Scope Use

- Court verdict prediction
- Automated legal advice
- Judicial decision-making
- Legal eligibility determination
- Consequential decisions about individuals
- Replacement of qualified legal professionals

## Model Export

The inference artifacts consist of:

- metadata.json
- vocabulary.json
- weights.npz

The numerical model is loaded using NumPy with
allow_pickle=False.

The distributed inference engine does not deserialize
pickle or joblib model files.

Export parity was verified against the original model
using all 2536 validation documents.

## Limitations

- Limited classification accuracy
- Class imbalance
- Ambiguous legal relationships
- Potential case-level leakage
- Uncalibrated decision scores
- English-language input only
- No independent external legal benchmark

All predictions require human verification.

## Disclaimer

LegalAI is experimental research software and does not
constitute legal advice.
