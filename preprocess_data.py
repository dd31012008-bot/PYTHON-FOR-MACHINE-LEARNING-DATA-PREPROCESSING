"""Clean, explore, encode, scale and export a sample dataset."""
from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]

def main():
    source = ROOT / "data" / "employee_sample_raw.csv"
    if not source.exists():
        raise FileNotFoundError("Run python src/generate_data.py first.")
    df = pd.read_csv(source)

    # Basic inspection and quality checks
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values before cleaning:\n", df.isna().sum())
    print("\nDuplicate employee IDs:", df["employee_id"].duplicated().sum())

    # Keep identifier and target separate from model features.
    target = "performance_score"
    id_col = "employee_id"
    X = df.drop(columns=[id_col, target])
    y = df[target]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Fit/transform demonstration. In predictive modeling, split first and fit
    # this preprocessor on training data only to avoid data leakage.
    transformed = preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out()
    clean = pd.DataFrame(transformed, columns=feature_names)
    clean.insert(0, id_col, df[id_col].values)
    clean[target] = y.values

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    clean.to_csv(out / "employee_sample_preprocessed.csv", index=False)
    report = {
        "rows": int(len(df)),
        "columns_before": int(df.shape[1]),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "missing_values_before": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_employee_ids": int(df[id_col].duplicated().sum()),
        "processed_feature_count": int(len(feature_names)),
        "target": target,
        "note": "Synthetic educational data. For model evaluation, split before fitting preprocessing."
    }
    (out / "preprocessing_summary.json").write_text(json.dumps(report, indent=2))
    print("\nPreprocessed shape:", clean.shape)
    print("Saved preprocessed CSV and preprocessing summary in outputs/")

if __name__ == "__main__":
    main()
