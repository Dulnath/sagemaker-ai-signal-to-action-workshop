import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from insight import explain, redact  # noqa: E402

HIGH = {"category": "high_volatility", "score": 0.74, "modelVersion": "v1"}
OK = json.dumps({"summary": "Volatility is likely to expand over the next week.", "risk_level": "high"})


class Stub:
    def __init__(self, text=OK, stop="end_turn", error=None):
        self.text, self.stop, self.error, self.calls = text, stop, error, []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {"stopReason": self.stop, "output": {"message": {"content": [{"text": self.text}]}}}


def run(stub, note=""):
    return explain(HIGH, note, stub, "model", "gr", "1")


def test_success():
    out = run(Stub())
    assert out["source"] == "bedrock" and out["risk_level"] == "high"


def test_pii_redacted_before_model():
    stub = Stub()
    note = "Mail jane.doe@example.com or call +1 415 555 0134, card 4111 1111 1111 1111, ssn 123-45-6789"
    out = run(stub, note)
    sent = json.dumps(stub.calls[0])
    for secret in ("jane.doe", "415 555", "4111", "123-45"):
        assert secret not in sent
    assert out["redactions"] == {"EMAIL": 1, "CARD": 1, "SSN": 1, "PHONE": 1}
    assert redact("nothing here")[1] == {}


def test_guardrail_always_attached():
    stub = Stub()
    run(stub)
    assert stub.calls[0]["guardrailConfig"]["guardrailIdentifier"] == "gr"


def test_guardrail_intervention_falls_back():
    assert run(Stub(stop="guardrail_intervened"))["reason"] == "guardrail_intervened"


def test_unsafe_output_blocked():
    bad = json.dumps({"summary": "You should buy NFLX shares now.", "risk_level": "high"})
    out = run(Stub(bad))
    assert out["source"] == "fallback" and "unsafe" in out["reason"] and "buy" not in out["summary"]


def test_pii_in_output_blocked():
    bad = json.dumps({"summary": "Contact bob@example.com for details.", "risk_level": "high"})
    assert run(Stub(bad))["source"] == "fallback"


def test_schema_and_consistency_enforced():
    for text in ("not json", "[]", json.dumps({"summary": "x"}),
                 json.dumps({"summary": "calm", "risk_level": "low"}),  # contradicts classifier
                 json.dumps({"summary": "ok", "risk_level": "high", "extra": 1})):
        assert run(Stub(text))["source"] == "fallback", text


def test_dependency_failure_is_safe():
    for error in (TimeoutError("read timeout secret-detail"), RuntimeError("ThrottlingException")):
        out = run(Stub(error=error))
        assert out["source"] == "fallback" and "secret-detail" not in json.dumps(out)
        assert out["risk_level"] == "high"
