# Assessment prototype: Netflix volatility signal → insight → action

Two capabilities on AWS: a **custom model** (SageMaker pipeline → gate → registry approval → separate deploy workflow → IAM-authenticated endpoint) and a **managed foundation model** (Bedrock, behind redaction, a guardrail, output validation and a safe fallback). Built on the workshop code; data is the provided `Netflix_stock_history.csv` (public price history, no PII).

## Use case and model

| | |
|---|---|
| Signal | Daily Netflix OHLCV ([data/netflix_stock_history.csv](../data/netflix_stock_history.csv)). 7 scale-free features: returns, short/long volatility ratios, range, volume change ([src/dataset.py](../src/dataset.py)). |
| Insight | `high_volatility` if realised volatility over the next 5 trading days exceeds the trailing 20-day volatility, else `normal`. Score and `modelVersion` returned. |
| Action | [src/action.py](../src/action.py) routes to `risk_alert`, `monitor`, or `review` when the score is below the routing threshold. |
| Model | Scaled logistic regression, `class_weight=balanced`. Model choice is not the point. |

Design choices that matter: the label is *relative* (a fixed 2.5% threshold gave an 84% majority class and was useless after Netflix calmed down); the split is **chronological** (train on the oldest 80%, test on the newest 20%, 1,020 days) so there is no look-ahead leakage.

## Evaluation criteria (the registration gate)

Defined once in [src/gate.py](../src/gate.py), read by the pipeline definition and by the local test.

| Criterion | Threshold | Why |
|---|---|---|
| ROC AUC | ≥ 0.60 | Ranking skill must beat chance (0.50). Accuracy is not gated: "always normal" already scores ~64%. |
| High-volatility recall | ≥ 0.60 | The costly error is a missed volatility spike; a false alarm only costs a glance. |

Precision and accuracy are recorded in the report for the approver but do not gate. Thresholds are modest because the signal is noisy. Baseline result (`local-v1`): AUC 0.749, recall 0.804, precision 0.508, accuracy 0.649.

## Pipeline, approval, deployment, inference

1. `bash scripts/deploy.sh <release>` runs the SageMaker Pipeline: `TrainModel` → `EvaluateModel` → `CheckEvaluationGate` (both metrics must pass) → `RegisterCandidate` (`PendingManualApproval`) or `RejectBelowThreshold` (execution fails, **no package**).
2. A human reviews `evaluation.json` in Model Registry and sets the package to **Approved**.
3. A separate workflow, [deploy-approved.yml](../.github/workflows/deploy-approved.yml), takes the package ARN. It refuses anything not `Approved`+`Completed`, assumes an AWS role by GitHub OIDC, and deploys the exact artifact and image digest. Build and deploy are separate so training credentials cannot release, and approval is the only door to production. [Why](mlops.md#why-separate-model-building-and-deployment)
4. Authenticated inference: the endpoint has no public URL; every call is SigV4-signed IAM.

```bash
aws sagemaker-runtime invoke-endpoint --endpoint-name "$WORKSHOP_STACK" \
  --content-type application/json --body fileb://events/stock-features.json artifacts/insight.json
```
Evidence: an unsigned request is rejected, and `modelVersion` equals the approved release.

### Failing model (local test)

```bash
python -m pytest -q -s tests/test_gate.py
```
`test_bad_model_fails_gate` trains on inverted labels and asserts the gate rejects it (`roc_auc=0.251 < 0.6`, `high_volatility_recall=0.196 < 0.6`). In AWS the same thresholds drive `CheckEvaluationGate`, so that model would hit `RejectBelowThreshold` and never be registered. CI runs these tests on every push.

### Rollback to a previously approved version (explained, not run)

1. Registry keeps every approved package version. Set the faulty version to **Rejected** so the deploy script can never pick it up.
2. In Model Registry find the last known-good version (Approved, with its evaluation report) and copy its ARN.
3. Run **Deploy approved SageMaker release** with that ARN. It redeploys the old artifact and image digest by CloudFormation update; SageMaker blue/green keeps the current fleet serving until the new one is healthy.
4. Automatic path: with `rollback_demo`, SageMaker's deployment guardrails watch the `…-candidate-model-latency` alarm and shift traffic back by themselves if it fires.
5. Verify: `describe-endpoint` shows `InService` and the previous endpoint config; the workflow's smoke test sends [events/stock-features.json](../events/stock-features.json) and fails unless `modelVersion` equals the old release; confirm the response schema and score range unchanged; check CloudWatch 4xx/5xx and latency are normal.

## Foundation model integration (Bedrock)

[src/insight.py](../src/insight.py) turns the classifier's insight plus an optional analyst note into a short narrative.

| Risk | Control |
|---|---|
| Sensitive data in the prompt | Regex redaction (email, phone, card, SSN) *before* the call; free text capped at 1,000 chars. Bedrock Guardrail ([bedrock-guardrail.yaml](../bedrock-guardrail.yaml)) anonymises names/addresses/emails/phones and blocks card and SSN on input and output. |
| Prompt injection | Note wrapped as untrusted data; guardrail `PROMPT_ATTACK` filter on input. |
| Unsafe output | Guardrail intervention → fallback. Then strict schema (`summary`, `risk_level` only), ≤500 chars, no buy/sell advice, price targets or guarantees, no PII, and `risk_level` must agree with the classifier. Any failure → fallback. |
| Dependency failure | 3 s connect / 10 s read timeout, 2 attempts, then deterministic fallback text. Error detail is never returned or logged, only the exception class. No guardrail configured → no call (fail closed). |

Only validated fields leave the module; nothing downstream sees raw model text.

Run (needs Bedrock model access in your region; `BEDROCK_MODEL_ID` is a model or inference-profile ID you have enabled):

```bash
aws cloudformation deploy --template-file bedrock-guardrail.yaml --stack-name nflx-guardrail
export BEDROCK_MODEL_ID=<enabled model id>
export BEDROCK_GUARDRAIL_ID=<output BedrockGuardrailId> BEDROCK_GUARDRAIL_VERSION=<output BedrockGuardrailVersion>
python src/insight.py artifacts/insight.json --note "Call me on +1 415 555 0134 or jane.doe@example.com about NFLX"
```
Expect `source: bedrock`, `redactions: {EMAIL: 1, PHONE: 1}`. Offline proof of every control above (no AWS needed): `python -m pytest -q tests/test_insight.py`. To show the dependency failure live, run with a wrong `BEDROCK_MODEL_ID`; the output is `source: fallback, reason: dependency_error:…`.

## Cost and cleanup

One `ml.t2.medium` endpoint, small pipeline jobs, a few Bedrock calls. After capturing evidence, delete the stacks in [costing.md](costing.md) (endpoint first, then pipeline, registry, Studio, assets) and `nflx-guardrail`, then empty the S3 bucket and ECR repo.
