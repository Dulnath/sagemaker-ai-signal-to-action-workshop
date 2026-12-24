from pathlib import Path
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from dataset import split_stock


def fit(X_train, y_train):
    # class_weight=balanced favours recall on the minority (volatility-expansion) class.
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]).fit(np.asarray(X_train), y_train)


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    data_path = Path(os.environ.get("WORKSHOP_DATA_PATH", ROOT / "data/netflix_stock_history.csv"))
    X_train, X_test, y_train, y_test = split_stock(data_path)
    model = fit(X_train, y_train)
    if os.environ.get("WORKSHOP_EVALUATE_SEPARATELY") != "true":
        print(f"Train: {len(X_train)} | Test: {len(X_test)} | test accuracy: {model.score(np.asarray(X_test), y_test):.3f}")

    model_dir = Path(os.environ.get("WORKSHOP_MODEL_DIR", ROOT / "artifacts"))
    artifact = model_dir / "volatility_classifier.joblib"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact)
    if version := os.environ.get("WORKSHOP_MODEL_VERSION"):
        (model_dir / "model-version.txt").write_text(f"{version}\n", encoding="utf-8")
    print(f"Saved model to: {artifact}")
