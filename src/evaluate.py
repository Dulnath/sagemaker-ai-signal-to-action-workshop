"""Evaluate a trained artifact on the most recent (held-out) 20% of trading days."""

import argparse
import json
from pathlib import Path
import tarfile

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from dataset import split_stock


def archive_member(archive, name):
    for member in archive.getmembers():
        if member.isfile() and member.name.removeprefix("./") == name:
            return archive.extractfile(member)
    raise ValueError(f"Missing {name} in model archive")


def evaluate_model(model, version, X_test, y_test):
    predictions = model.predict(np.asarray(X_test))
    return {
        "modelVersion": version,
        "test_count": len(y_test),
        "high_volatility_test_count": int(y_test.sum()),
        "multiclass_classification_metrics": {
            "accuracy": {"value": accuracy_score(y_test, predictions)},
            "roc_auc": {"value": roc_auc_score(y_test, model.predict_proba(np.asarray(X_test))[:, 1])},
            "high_volatility_recall": {"value": recall_score(y_test, predictions, zero_division=0)},
            "high_volatility_precision": {"value": precision_score(y_test, predictions, zero_division=0)},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    with tarfile.open(args.model, "r:gz") as archive:
        with archive_member(archive, "volatility_classifier.joblib") as model_file:
            model = joblib.load(model_file)
        with archive_member(archive, "model-version.txt") as version_file:
            version = version_file.read().decode().strip()

    _, X_test, _, y_test = split_stock(args.data)
    result = evaluate_model(model, version, X_test, y_test)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
