"""Local proof that the registration gate accepts a good model and rejects a bad one."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import split_stock  # noqa: E402
from evaluate import evaluate_model  # noqa: E402
from gate import check_gate  # noqa: E402
from train import fit  # noqa: E402

DATA = ROOT / "data/netflix_stock_history.csv"


@pytest.fixture(scope="module")
def split():
    return split_stock(DATA)


def test_split_is_chronological(split):
    X_train, X_test, _, _ = split
    assert len(X_train) > len(X_test) > 500


def test_good_model_passes_gate(split):
    X_train, X_test, y_train, y_test = split
    passed, failures = check_gate(evaluate_model(fit(X_train, y_train), "good", X_test, y_test))
    assert passed, failures


def test_bad_model_fails_gate(split):
    """A model trained on inverted labels (a bad/corrupted training run) must be rejected."""
    X_train, X_test, y_train, y_test = split
    bad = fit(X_train, 1 - y_train)
    passed, failures = check_gate(evaluate_model(bad, "bad", X_test, y_test))
    assert not passed and len(failures) == 2  # both criteria trip
    print("REJECTED:", failures)
