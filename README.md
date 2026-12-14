# Python for Machine Learning & Data Preprocessing

Week 1 internship project covering Python-based data inspection, cleaning, missing-value handling, feature preparation, categorical encoding, normalization, and exploratory data analysis.

> **Dataset note:** The included employee-style dataset is synthetic and created only for learning. It is not real employee or company data.

## Project structure
```text
week1-python-ml-data-preprocessing/
├── data/
│   ├── employee_sample_raw.csv
│   └── README.txt
├── outputs/
├── src/
│   ├── generate_data.py
│   └── preprocess_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup
Python 3.10+ recommended.
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python src/generate_data.py
python src/preprocess_data.py
```
Outputs are saved in `outputs/`.

## Preprocessing workflow
1. Load the CSV using pandas.
2. Inspect dimensions, data types, missing values, and duplicate identifiers.
3. Separate the identifier, predictor features, and target.
4. Impute numeric missing values with the median.
5. Impute categorical missing values with the most frequent category.
6. One-hot encode categorical features.
7. Standardize numeric features using StandardScaler.
8. Export the transformed dataset and a JSON summary.

## Exploratory analysis
Use `df.describe()`, `df.isna().sum()`, `df.nunique()`, and `df.groupby("department")["performance_score"].mean()` to explore distributions and group patterns. The script prints initial quality checks.

## Important modeling practice
The script demonstrates transformations on the full sample for a preprocessing exercise. Before training or evaluating a predictive model, split the data first and fit imputers, encoders, and scalers only on training data (preferably through a scikit-learn Pipeline). This prevents data leakage.

## Suggested repository description
Python data preprocessing project using NumPy, Pandas, and Scikit-learn: data cleaning, missing-value treatment, categorical encoding, normalization, and EDA.

Suggested topics: `python` `numpy` `pandas` `data-preprocessing` `machine-learning` `scikit-learn`
