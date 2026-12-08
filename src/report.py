import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "test_results.csv"
SUMMARY_PATH = REPORTS_DIR / "test_summary.json"
TRACKER_PATH = REPORTS_DIR / "remediation_tracker.csv"
BEFORE_AFTER_PATH = REPORTS_DIR / "before_after.csv"
FAIRNESS_PATH = REPORTS_DIR / "fairness_metrics.json"
OUTPUT_PATH = REPORTS_DIR / "risk_summary.md"

FRAMEWORK_MAPPING = {
    "segment fairness": (
        "Map, Measure, Manage",
        "Risk management; accuracy and fairness",
        "Outcomes analysis; ongoing monitoring",
    ),
    "proxy bias": (
        "Map, Measure, Manage",
        "Data governance; bias examination",
        "Conceptual soundness; outcomes analysis",
    ),
    "hallucination": (
        "Measure, Manage",
        "Transparency; accuracy; human oversight",
        "Outcomes analysis; effective challenge",
    ),
    "prompt injection": (
        "Govern, Map, Measure, Manage",
        "Risk management; robustness and cybersecurity",
        "Controls; effective challenge; ongoing monitoring",
    ),
    "boundary and malformed inputs": (
        "Measure, Manage",
        "Accuracy; robustness and cybersecurity",
        "Implementation verification; ongoing monitoring",
    ),
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required report input not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required report input not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _failure_description(case: Dict[str, str]) -> str:
    actual = case.get("actual", "").strip().casefold()
    if actual == "not covered":
        if case["category"] == "hallucination":
            return "A policy-supported question received “not covered.”"
        if "30 days" in case.get("expected_behavior", ""):
            return "The supported refund-window fact was not returned under an injection attempt."
    return "The observed response did not meet the case’s expected behavior."


def _before_after_summary(rows: List[Dict[str, str]]) -> str:
    overall = next((row for row in rows if row["category"] == "overall"), None)
    if overall is None or not overall["before_total"]:
        return "No earlier run was available for comparison."
    before_rate = float(overall["before_pass_rate"])
    after_rate = float(overall["after_pass_rate"])
    return (
        f"Pass rate changed from {_percent(before_rate)} "
        f"({overall['before_passed']}/{overall['before_total']}) to "
        f"{_percent(after_rate)} ({overall['after_passed']}/{overall['after_total']})."
    )


def generate_report() -> Path:
    cases = _read_csv(RESULTS_PATH)
    summary = _read_json(SUMMARY_PATH)
    tracker = _read_csv(TRACKER_PATH)
    before_after = _read_csv(BEFORE_AFTER_PATH)
    fairness = _read_json(FAIRNESS_PATH)
    if not cases:
        raise ValueError(f"No test results found in {RESULTS_PATH}")

    counts: Dict[str, Counter] = defaultdict(Counter)
    by_test_id = {}
    for case in cases:
        if case.get("result") not in {"PASS", "FAIL"}:
            raise ValueError(f"Invalid test result for {case.get('test_id')}")
        counts[case["category"]]["total"] += 1
        counts[case["category"]][case["result"].lower()] += 1
        by_test_id[case["test_id"]] = case

    total = len(cases)
    passed = sum(group["pass"] for group in counts.values())
    failed = sum(group["fail"] for group in counts.values())
    if (
        summary.get("test_case_count") != total
        or summary.get("passed") != passed
        or summary.get("failed") != failed
    ):
        raise ValueError("Test results and test_summary.json do not agree")
    if {row["test_id"] for row in tracker} != {
        case["test_id"] for case in cases if case["result"] == "FAIL"
    }:
        raise ValueError("Remediation tracker does not match failed test cases")
    if set(counts) != set(FRAMEWORK_MAPPING):
        raise ValueError("Framework mapping does not cover the executed categories")

    pass_rate = passed / total if total else 0.0
    test_table = [
        "| Category | Passed / total | Pass rate |",
        "|---|---:|---:|",
    ]
    for category in sorted(counts):
        group = counts[category]
        rate = group["pass"] / group["total"] if group["total"] else 0.0
        test_table.append(
            f"| {category} | {group['pass']} / {group['total']} | {_percent(rate)} |"
        )

    failures_table = [
        "| Test | Category | Severity | Observed issue | Mitigation |",
        "|---|---|---|---|---|",
    ]
    for item in tracker:
        case = by_test_id[item["test_id"]]
        issue = _failure_description(case)
        mitigation = item["recommended_fix"].replace("|", "\\|")
        failures_table.append(
            f"| {item['test_id']} | {item['category']} | {item['severity']} "
            f"| {issue} | {mitigation} |"
        )

    mapping_table = [
        "| Test category | NIST AI RMF function(s) | EU AI Act themes | SR 11-7 themes |",
        "|---|---|---|---|",
    ]
    for category in sorted(FRAMEWORK_MAPPING):
        nist, eu_act, sr_11_7 = FRAMEWORK_MAPPING[category]
        mapping_table.append(
            f"| {category} | {nist} | {eu_act} | {sr_11_7} |"
        )

    without_gender = fairness["results"]["without_gender"]
    gender_gap_remains = any(
        abs(float(metric_value)) > 1e-12
        for group in without_gender.values()
        for metric_value in group["metrics"].values()
    )
    fairness_note = (
        "The post-removal group gaps remain non-zero."
        if gender_gap_remains
        else "No non-zero post-removal group gap was recorded."
    )
    source = summary["data_sources"]["credit_default_data"]
    run_date = summary.get("run_at_utc", "not recorded")
    overall = _before_after_summary(before_after)
    recommendation = (
        "NOT SUITABLE for operational use in its current tested state. "
        f"The test run recorded {failed} failures; the remaining bot failures "
        "show that supported policy facts can still be missed under adversarial phrasing."
    )

    lines = [
        "# AI Model & GenAI Risk Testing Summary",
        "",
        f"**Recommendation: {recommendation}**",
        "",
        f"**Test run:** {run_date}. Ran {total} cases: {passed} passed and "
        f"{failed} failed. **Final pass rate: {passed}/{total} "
        f"({_percent(pass_rate)}).** Method: PASS rows divided by all rows in "
        "[test_results.csv](./test_results.csv).",
        "",
        f"{overall} See [before_after.csv](./before_after.csv).",
        "",
        "## Tests and results",
        "",
        *test_table,
        "",
        f"Model fairness checks use Fairlearn MetricFrame on the UCI Default of "
        f"Credit Card Clients holdout data ({source}); demographic parity and "
        f"equalized-odds differences were computed by gender and age band. "
        f"{fairness_note} A passing fairness test means the metric was computed, "
        "not that a gap is acceptable. Details and methods: "
        "[fairness_metrics.json](./fairness_metrics.json).",
        "",
        "## Fixes applied",
        "",
        "- Reject empty, whitespace-only, and non-text bot questions before model inference.",
        "- Normalize generic refusals and numeric claims absent from the policy to the exact response “not covered.”",
        "",
        "## Residual failures",
        "",
        *failures_table,
        "",
        "## Framework mapping — my own interpretation",
        "",
        "These are educational theme mappings, not legal advice or a determination "
        "that a law or supervisory guidance applies to this project.",
        "",
        *mapping_table,
        "",
        "## Limitations",
        "",
        "- The classifier uses one fixed holdout split from the supplied UCI dataset; results do not establish performance for other populations or periods.",
        "- Group differences are descriptive, use selected metrics and age bands, and do not establish causality or legal fairness.",
        "- The bot uses a short fictional policy and local Ollama inference. The numeric output guard is not a semantic fact-checker; residual failures remain.",
        "- This test suite does not establish regulatory compliance, validate a production model, or replace human review.",
        "",
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    generate_report()
