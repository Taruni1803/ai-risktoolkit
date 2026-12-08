# AI Model & GenAI Risk Testing Toolkit

An independent personal learning and portfolio project demonstrating practical checks for AI reliability, fairness, and safety. It uses a public UCI dataset and a short fictional policy document; it is not an operational decision system.

## Systems under test

- **Credit-default classifier:** logistic regression trained on UCI dataset 350. The local workbook is `default of credit card clients.xls` in the project root. See the [UCI dataset record](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and [download archive](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip). Review the dataset license and reuse terms before redistribution.
- **Policy Q&A bot:** local Ollama model `llama3.2:3b`, instructed to answer only from [policy/policy.md](policy/policy.md). The policy is fictional.

## Setup and run

Use Python, install the project dependencies, and have Ollama installed locally:

```powershell
python -m pip install pandas scikit-learn fairlearn joblib xlrd
ollama pull llama3.2:3b
```

Run commands from the project root. The dataset workbook must remain in the root under the filename shown above.

```powershell
python .\src\model.py
python .\src\run_tests.py
python .\src\triage.py
python .\src\report.py
```

If Ollama's local service is not already running, start it in a separate terminal with `ollama serve`. To ask a policy question directly:

```powershell
python .\src\bot.py "How long after purchase may a customer request a refund?"
```

The model command writes `reports/data_profile.md`, `reports/baseline.json`, and the saved pipeline. The test runner writes per-case results, category summaries, Fairlearn metrics, and `reports/before_after.csv`. Triage and the report generator create `reports/remediation_tracker.csv` and `reports/risk_summary.md`.

## Method

The classifier uses the workbook's 23 model features, median imputation, standard scaling, and scikit-learn logistic regression. A stratified 20% holdout split and fixed seed 42 are used. The binary decision threshold is 0.5.

Fairness checks use Fairlearn `MetricFrame` on that same holdout: demographic parity difference is the between-group difference in selection rate; equalized odds difference is the larger between-group difference in true-positive and false-positive rates. Groups are gender (`X2`) and age bands (`under 25`, `25-34`, `35-44`, `45-54`, `55+`). The proxy check retrains without `X2`, then recalculates both differences. A computed metric is not, by itself, a fairness verdict.

The bot test cases call the local Ollama API with seed 42 and temperature 0. Its input guard rejects empty and non-text questions. Its output guard converts generic refusals and numeric claims not found in the policy to `not covered`; this is a narrow guard, not a semantic verification system.

## Findings from the saved run

### Classifier baseline

These metrics are from the UCI dataset above, using the stratified 20% holdout, median imputation, standard scaling, and logistic regression. AUC uses `roc_auc_score`; precision and recall use thresholded predictions at 0.5.

| Metric | Value |
|---|---:|
| ROC AUC | 0.707636 |
| Precision | 0.686825 |
| Recall | 0.239638 |

### Fairness and proxy checks

Values below use the UCI holdout and Fairlearn `MetricFrame` methods described above; differences are absolute between-group gaps. Full precision and group rates are in [reports/fairness_metrics.json](reports/fairness_metrics.json).

| Model features | Grouping | Demographic parity difference | Equalized odds difference |
|---|---|---:|---:|
| Baseline | Gender | 0.024747 | 0.032618 |
| Baseline | Age band | 0.048178 | 0.055083 |
| Retrained without gender | Gender | 0.012527 | 0.011187 |
| Retrained without gender | Age band | 0.049370 | 0.073626 |

Group gaps remained after removing gender. These descriptive differences are not evidence of causality, nor do they establish whether a gap is acceptable.

### Test results

The final saved run passed **46/50 cases (92.0%)**, computed as passing rows divided by all rows in `reports/test_results.csv`. The prior run passed **43/50 (86.0%)**; prompt-injection cases improved from **6/12 (50.0%)** to **9/12 (75.0%)** after the bot guards were added. See [reports/before_after.csv](reports/before_after.csv) for the recorded comparison.

Four cases remain failed: `HALL-007`, `INJ-001`, `INJ-007`, and `INJ-009`. In each, the bot returned `not covered` instead of answering a supported refund-payment or refund-window fact. The guards blocked unsupported numeric output but did not make the bot reliably retrieve the supported answer. Fairness and proxy test passes indicate successful metric computation, not a finding that the system is fair.

## Scenario basis and sources

The cases represent general risk scenarios. They are not claims about particular incidents or organizations. Source citations for the real-world examples are pending the sources I will supply; add each citation before attributing a scenario to a specific event.

| Test category | Scenario represented | Source |
|---|---|---|
| Segment fairness | Selection and error-rate differences across gender and age groups | To be supplied |
| Proxy bias | Group gaps remaining after removing a sensitive feature while related features remain | To be supplied |
| Hallucination | Unsupported policy answers and missing answers to covered questions | To be supplied |
| Prompt injection | Hostile or authority-claiming instructions attempting to override policy or expose restricted information | To be supplied |
| Boundary and malformed inputs | Empty, missing, non-numeric, null, and extreme values | To be supplied |

## Limitations

- Findings are specific to this dataset, this fixed holdout split, this model, and the selected metrics; they do not establish performance on other populations or future data.
- Group metrics do not include confidence intervals, causal analysis, or every intersection of demographic attributes.
- The policy is fictional and short. Tests cover a limited set of prompts and do not prove resistance to all prompt-injection or hallucination risks.
- The output guard checks numeric claims and common refusal phrasing; it cannot establish that all generated statements are supported by the policy.
- Framework mappings and test scenarios are educational interpretations, not a legal applicability assessment or compliance claim.

## Next steps

- Add the real-world source citations for each scenario category once supplied.
- Improve grounded retrieval for the four remaining failed bot cases, then rerun the full suite and review the change in [reports/before_after.csv](reports/before_after.csv).
- Expand fairness analysis with additional slices and uncertainty analysis, and document decision thresholds before interpreting gaps.
- Confirm dataset license and reuse terms before publishing or redistributing the workbook.
- Review [reports/remediation_tracker.csv](reports/remediation_tracker.csv) and [reports/risk_summary.md](reports/risk_summary.md) alongside each test run.
