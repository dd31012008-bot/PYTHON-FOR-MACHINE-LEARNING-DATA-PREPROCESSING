"""Generate a reproducible synthetic employee dataset with missing values."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    rng = np.random.default_rng(7)
    n = 600
    age = rng.integers(18, 66, n).astype(float)
    income = rng.normal(52000, 15000, n).clip(15000, 120000)
    experience = (age - 21 - rng.integers(0, 8, n)).clip(0, 40).astype(float)
    education = rng.choice(["High School", "Bachelor", "Master", "PhD"], n,
                           p=[.25, .45, .23, .07])
    city = rng.choice(["Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Delhi"], n)
    department = rng.choice(["Sales", "IT", "Operations", "Finance", "HR"], n)
    satisfaction = rng.integers(1, 6, n).astype(float)
    edu_bonus = pd.Series(education).map(
        {"High School": 0, "Bachelor": 5, "Master": 9, "PhD": 12}).to_numpy()
    dept_bonus = pd.Series(department).map(
        {"Sales": 2, "IT": 8, "Operations": 4, "Finance": 6, "HR": 3}).to_numpy()
    score = 35 + experience*.45 + edu_bonus + dept_bonus + satisfaction*2
    score += (income-52000)/10000*.7 + rng.normal(0, 6, n)
    data = pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(1, n+1)],
        "age": age, "annual_income": income.round(0),
        "years_experience": experience, "education": education,
        "city": city, "department": department,
        "job_satisfaction": satisfaction,
        "performance_score": np.clip(score, 0, 100).round(1)
    })
    # Deliberately introduce missing values in predictor columns for preprocessing practice.
    for column, fraction in {"age": .04, "annual_income": .06,
        "years_experience": .05, "education": .03, "city": .04,
        "department": .02, "job_satisfaction": .05}.items():
        rows = rng.choice(n, size=int(n*fraction), replace=False)
        data.loc[rows, column] = np.nan
    output = ROOT / "data" / "employee_sample_raw.csv"
    output.parent.mkdir(exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Saved {len(data)} synthetic records to {output}")

if __name__ == "__main__":
    main()
