"""Single source of truth for the model-registration gate.

Why these criteria (class 1 = volatility about to expand, ~37% of days):
- roc_auc >= 0.60: ranking skill clearly above chance (0.50); accuracy alone is misleading
  because always predicting "normal" already scores ~64%.
- high_volatility_recall >= 0.60: the costly error is a missed volatility spike, so the
  model must catch most of them. Precision is reported but not gated (false alarms only
  cost a human glance).
Thresholds are deliberately modest: this is a small, noisy financial signal.
"""

GATE = {"roc_auc": 0.60, "high_volatility_recall": 0.60}


def check_gate(report):
    """Return (passed, failures) for an evaluation report dict."""
    metrics = report["multiclass_classification_metrics"]
    failures = [
        f"{name}={metrics[name]['value']:.3f} < {minimum}"
        for name, minimum in GATE.items()
        if metrics[name]["value"] < minimum
    ]
    return not failures, failures
