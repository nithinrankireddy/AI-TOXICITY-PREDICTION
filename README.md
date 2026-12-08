# AI Toxicity Prediction

A machine learning-based molecular toxicity screening application built using Python, RDKit, Scikit-learn, and Streamlit.

The application accepts a molecule's SMILES representation, calculates its molecular descriptors, and predicts whether it is positive or negative under a simplified Tox21-based toxicity screening definition.

## Features

- Accepts molecular structures through SMILES notation.
- Generates molecular descriptors using RDKit.
- Uses a Random Forest classification model.
- Predicts Toxic or Non-Toxic screening labels.
- Displays predicted positive-class probability.
- Uses a validation-selected classification threshold.
- Provides an interactive Streamlit interface.

## Dataset

This project uses the **Tox21 dataset**, which contains results from 12 biological assay endpoints.

For this project, a combined binary target is created:

- **Toxic (1):** Positive in at least one of the 12 assay endpoints.
- **Non-Toxic (0):** Negative in all 12 assay endpoints.
- Molecules with incomplete results and no positive assay are excluded from training.

The resulting dataset contains:

| Category | Molecules |
|---|---:|
| Positive | 2,872 |
| Negative | 2,403 |
| Unknown / excluded | 2,556 |
| Total | 7,831 |

## Molecular Descriptors

The model uses seven molecular descriptors generated with RDKit:

1. Molecular Weight (MolWt)
2. LogP
3. Topological Polar Surface Area (TPSA)
4. Hydrogen Bond Donors (HBD)
5. Hydrogen Bond Acceptors (HBA)
6. Rotatable Bonds
7. Ring Count

## Model

- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Class balancing: `balanced`
- Data split: 60% training, 20% validation, 20% testing
- Classification threshold: Selected using validation F1-score

### Test Performance

| Metric | Non-Toxic | Toxic |
|---|---:|---:|
| Precision | 0.75 | 0.76 |
| Recall | 0.70 | 0.80 |
| F1-score | 0.72 | 0.78 |

Additional metrics:

- Accuracy: 75%
- Average Precision: 0.8589

Confusion Matrix:

```text
[[336 145]
 [114 460]]
```

## Tech Stack

- Python
- Pandas
- NumPy
- RDKit
- Scikit-learn
- Joblib
- Streamlit

## Project Structure

```text
AI-Toxicity-Prediction/
│
├── data/
│   ├── tox21.csv
│   └── features.csv
│
├── model/
│   └── toxicity_model.pkl
│
├── notebooks/
│
├── src/
│   ├── app.py
│   ├── descriptors.py
│   ├── generate_features.py
│   ├── load_data.py
│   ├── predict.py
│   └── train_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/nithinrankireddy/AI-Toxicity-Prediction.git
cd AI-Toxicity-Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Run the Streamlit application

```bash
streamlit run src/app.py
```

Enter a molecule's SMILES representation and click **Predict**.

### Run terminal prediction

```bash
python src/predict.py
```

### Regenerate molecular features

```bash
python src/generate_features.py
```

### Train the model

```bash
python src/train_model.py
```

## Important Disclaimer

This project is an educational machine learning experiment based on Tox21 biological assay data.

The Toxic and Non-Toxic labels are simplified screening labels derived from the 12 assay endpoints. They do not establish overall human toxicity, clinical safety, or whether a chemical is safe for consumption or exposure.

The model should not be used for medical, pharmaceutical, regulatory, or real-world safety decisions.