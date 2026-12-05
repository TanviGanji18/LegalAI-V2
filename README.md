
<div align="center">

# ⚖️ LegalAI V2

### Intelligent Legal Citation Relationship Classification

*From academic machine learning research to a published AI agent skill.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DL-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Version](https://img.shields.io/badge/Version-2.0.0-blue?style=for-the-badge)
![Agensi](https://img.shields.io/badge/Agensi-Published-success?style=for-the-badge)

[Project Overview](#project-overview) •
[Architecture](#system-architecture) •
[Performance](#model-performance) •
[Dashboard](#dashboard) •
[Marketplace](#marketplace-publication)

</div>

---

## Project Overview

LegalAI V2 is an experimental Natural Language Processing
and Machine Learning system designed to classify relationships
between English legal passages and previously cited court
decisions.

The project evolved from an initial LSTM-based classifier
into an optimized machine learning system with a modern
Streamlit dashboard and standalone AI agent integration.

LegalAI V2 has been packaged, tested and published on the
Agensi AI Skill Marketplace.

## Key Features

- Classification across 10 legal citation relationship categories
- Ranked alternative predictions
- Local CPU-based inference
- Structured JSON results
- Decision margin analysis
- Text and plain text file support
- Interactive Streamlit dashboard
- Session-based analysis history
- Model performance visualization
- Standalone AI agent integration
- Lightweight commercial release package
- Human verification safeguards

## Supported Citation Relationships

| Category | Meaning |
|---|---|
| Affirmed | Upholds a previous decision |
| Applied | Applies an existing legal principle |
| Approved | Expresses approval of a cited authority |
| Cited | References a previous decision |
| Considered | Examines a cited decision |
| Discussed | Discusses a previous judgment |
| Distinguished | Differentiates a case based on relevant circumstances |
| Followed | Follows an existing precedent |
| Referred To | Refers to another legal authority |
| Related | Identifies a related legal decision |

These descriptions are simplified educational explanations.

## System Architecture

```mermaid
flowchart TD
    A[Legal Text Dataset] --> B[Data Quality Analysis]
    B --> C[Data Cleaning and Deduplication]
    C --> D[Stratified Train Validation Test Split]
    D --> E[Feature Engineering]
    E --> F[Machine Learning Models]
    E --> G[Deep Learning Models]
    F --> H[Model Comparison]
    G --> H
    H --> I[Hyperparameter Optimization]
    I --> J[Final Model Evaluation]
    J --> K[Optimized TF-IDF and Linear SVM]
    K --> L[JSON and NPZ Model Export]
    L --> M[Local Inference Engine]
    M --> N[Streamlit Dashboard]
    M --> O[AI Agent Integration]
    O --> P[Agensi Marketplace]
```

## Dataset

The project uses the Legal Text Classification Dataset
available on Kaggle.

[Dataset Source](https://www.kaggle.com/datasets/amohankumar/legal-text-classification-dataset)

| Dataset Property | Value |
|---|---:|
| Original records | 24,985 |
| Missing text records | 176 |
| Conflicting-label records excluded | 3,009 |
| Same-label duplicate records removed | 4,894 |
| Cleaned records | 16,906 |
| Classification categories | 10 |
| Training records | 11,834 |
| Validation records | 2,536 |
| Testing records | 2,536 |

### Data Preparation

- Missing text removal
- Text normalization
- SHA-256-based exact text grouping
- Duplicate detection and removal
- Isolation of conflicting-label text groups
- Stratified dataset splitting
- Training-only feature fitting
- Exact text overlap verification

Raw and processed datasets are not distributed in this
repository. The Kaggle listing specifies Apache 2.0, but
underlying data provenance and commercial distribution
rights have not been independently verified.

## Models Explored

### Machine Learning

- Dummy Classifier
- Logistic Regression
- Linear Support Vector Machine

### Deep Learning

- Long Short-Term Memory (LSTM)
- Bidirectional LSTM (BiLSTM)

### Feature Engineering

- TF-IDF word unigrams
- TF-IDF word bigrams
- TF-IDF word trigrams
- Character-level n-grams
- Combined word and character features
- Tokenization and sequence padding for neural networks

## Model Optimization

A total of 60 optimization experiments were conducted
using different feature representations, regularization
parameters and class weighting strategies.

The final model was selected based on validation Macro F1.

### Validation Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority Class Baseline | 44.28% | 0.0614 |
| Logistic Regression | 40.50% | 0.3510 |
| Linear SVM | 48.26% | 0.3912 |
| LSTM | 25.35% | 0.1554 |
| Bidirectional LSTM | 26.22% | 0.2296 |
| Optimized Linear SVM | **48.62%** | **0.4075** |

The optimized Linear SVM achieved the highest validation
Macro F1 among the selected models shown above.

## Final Model

| Parameter | Configuration |
|---|---|
| Algorithm | Linear SVM |
| Feature extraction | TF-IDF |
| Word n-gram range | 1–2 |
| Feature count | 50,000 |
| Regularization C | 0.5 |
| Class weighting | Balanced |
| Output classes | 10 |
| Model version | 2.0.0 |
| Model artifact size | 4.59 MiB |
| Release ZIP size | 4.00 MiB |

## Model Performance

The final model was evaluated on 2,536 held-out test records.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 47.24% |
| Balanced Accuracy | 41.14% |
| Macro F1 | 0.3805 |
| Weighted F1 | 0.4741 |
| Correct Predictions | 1,198 |
| Incorrect Predictions | 1,338 |
| Majority Class Accuracy | 44.32% |

### Confusion Matrix

![Confusion Matrix](reports/test_confusion_matrix.png)

Additional evaluation results are available in the
[reports directory](reports/).

## Dashboard

LegalAI features a premium dark-themed Streamlit interface
with gold accents, interactive charts and six dedicated pages.

| Page | Functionality |
|---|---|
| Overview | Project introduction and model statistics |
| Document Analysis | Legal text classification and ranked predictions |
| Analysis History | Session-based prediction history |
| Analytics | Model evaluation and performance insights |
| Model Information | Architecture, dataset and technical information |
| User Guide | Usage instructions and limitations |


### Overview

![Overview](screenshots/overview.png)

### Document Analysis

![Document Analysis](screenshots/document-analysis.png)

### Analysis History

![Analysis History](screenshots/analysis-history.png)

### Analytics

![Analytics](screenshots/analytics.png)

### Model Information

![Model Information](screenshots/model-information.png)

### User Guide

![User Guide](screenshots/user-guide.png)


## AI Agent Integration

LegalAI was developed into a standalone AI agent skill
using the SKILL.md standard.

The packaged product supports:

- Command-line text input
- UTF-8 text file input
- Standard input
- Configurable ranked predictions
- Structured JSON responses
- Local model execution

The release model uses JSON metadata and compressed
numerical NPZ weights instead of pickle-based model
deserialization.

The exported model was verified against the original
classifier on all 2,536 validation records.

## Marketplace Publication

LegalAI V2 passed marketplace review and was published
on Agensi, a marketplace for AI agent skills.

[![Agensi](https://img.shields.io/badge/View_Listing-Agensi-DAA520?style=for-the-badge)](https://www.agensi.io/skills/legalai-legal-citation-relationship-classifier)

### Release Validation

- Eight functional package tests passed
- Five package verification checks passed
- Clean Windows Python environment tested
- Dependency installation verified
- ZIP integrity verified
- Model export prediction parity verified

Marketplace approval does not constitute independent
validation of model accuracy or dataset distribution rights.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas, SciPy |
| NLP | TF-IDF, Tokenization, NLTK |
| Visualization | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit, HTML, CSS |
| Model Storage | JSON, NPZ |
| Version Control | Git, GitHub |
| Development | Visual Studio Code |

## Project Structure

```text
LegalAI-V2/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── reports/
├── screenshots/
├── src/
│   ├── config.py
│   ├── data_analysis.py
│   ├── data_cleaning.py
│   ├── data_loader.py
│   ├── train_test_split.py
│   ├── preprocessing.py
│   ├── baseline_models.py
│   ├── model.py
│   ├── train.py
│   ├── optimize_models.py
│   ├── dataset_quality_audit.py
│   ├── final_evaluation.py
│   ├── inference.py
│   └── visualization.py
├── app.py
├── MODEL_CARD.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create a Python 3.12 virtual environment.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies.

```bash
python -m pip install -r requirements.txt
```

### Running the Dashboard

```bash
streamlit run app.py
```

**Important:** This repository is a public technical
showcase. The dashboard requires compatible trained model
artifacts and evaluation resources that are not included
in this repository.

The commands above describe the environment setup and
dashboard entry point, not a complete runnable installation.

## Repository Scope

This public repository showcases the development process,
selected source code, dashboard design and aggregate
evaluation results.

The following are intentionally excluded:

- Raw and processed datasets
- Trained model weights
- Model vocabulary
- Complete commercial release package
- Individual document predictions
- Private development files

## Known Limitations

- Experimental classification accuracy of 47.24%
- Significant class imbalance
- Ambiguous citation relationship labels
- Potential case-level overlap between dataset splits
- Limited generalization across legal systems
- Decision scores are not calibrated probabilities
- English text support only
- Independent human verification is required

LegalAI is intended for educational and research purposes.
It does not provide legal advice, predict court verdicts
or replace qualified legal professionals.

See [MODEL_CARD.md](MODEL_CARD.md) for further details.

## Future Enhancements

- Improved legal citation datasets
- Case-level independent evaluation
- Transformer-based legal language models
- Better minority-class classification
- Calibrated prediction probabilities
- Expanded legal document support
- Cross-platform agent compatibility testing

## Author

**Tanvi Ganji**

B.Tech — Computer Science and Engineering (Data Science)

Anurag University, Hyderabad

[![GitHub](https://img.shields.io/badge/GitHub-TanviGanji18-181717?style=for-the-badge&logo=github)](https://github.com/TanviGanji18)

---

<div align="center">

**LegalAI V2**

*Machine Learning · Natural Language Processing · AI Agents*

Developed by Tanvi Ganji

</div>
