import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from joblib import dump
import numpy as np
import json

RAW = Path("data/raw/train.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(RAW)
    y = df["SalePrice"]
    X = df.drop(columns=["SalePrice", "Id"])
    return X, y

def build_pipeline(X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols)
    ])

    model = Ridge(alpha=1.0)
    pipe = Pipeline([("pre", pre), ("model", model)])
    return pipe

def main():
    X, y = load_data()
    pipe = build_pipeline(X)

    # save the exact training columns
    feature_list = X.columns.tolist()

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rmse = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    print(f"CV RMSE: {rmse.mean():.0f} ± {rmse.std():.0f}")

    pipe.fit(X, y)

    MODEL_DIR.mkdir(exist_ok=True)
    dump(pipe, MODEL_DIR / "house_ridge.joblib")
    with open(MODEL_DIR / "house_features.json", "w") as f:
        json.dump(feature_list, f)

    print("Saved model to models/house_ridge.joblib")
    print("Saved feature list to models/house_features.json")

if __name__ == "__main__":
    main()
