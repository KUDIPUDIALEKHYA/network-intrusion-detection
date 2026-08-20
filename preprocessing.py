"""
Preprocessing utilities for the Network Intrusion Detection dataset.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
DROP_COLS = ["class", "label"]  # targets, not features


def load_and_prepare(csv_path: str, target: str = "label", test_size: float = 0.25, seed: int = 42):
    """
    Loads the dataset, one-hot encodes categorical features, scales numeric
    features, and splits into train/test sets.

    target: "label" (binary: normal/attack) or "class" (multi-class: normal/dos/probe/r2l/u2r)
    """
    df = pd.read_csv(csv_path)

    y_raw = df[target]
    X = df.drop(columns=DROP_COLS)

    X_encoded = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=False)

    label_enc = LabelEncoder()
    y = label_enc.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    numeric_cols = X_encoded.select_dtypes(include=["float64", "int64"]).columns
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train_scaled, X_test_scaled, y_train, y_test, label_enc, list(X_encoded.columns)
