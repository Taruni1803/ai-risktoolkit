import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
CASES_PATH = PROJECT_ROOT / "tests" / "test_cases.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "test_results.csv"
SUMMARY_PATH = REPORTS_DIR / "test_summary.json"
FAIRNESS_PATH = REPORTS_DIR / "fairness_metrics.json"
BEFORE_AFTER_PATH = REPORTS_DIR / "before_after.csv"

sys.path.insert(0, str(SRC_DIR))
import bot  # noqa: E402
import model  # noqa: E402


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _metric_frame(y_true: pd.Series, y_pred: np.ndarray, groups: pd.Series) -> Dict[str, Any]:
    metrics = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )
    differences = metrics.difference(method="between_groups")
    values = {
        "demographic_parity_difference": float(differences["selection_rate"]),
        "equalized_odds_difference": float(max(
            differences["true_positive_rate"],
            differences["false_positive_rate"],
        )),
    }
    by_group = metrics.by_group
    group_values = {}
    for group, row in by_group.iterrows():
        group_values[str(group)] = {
            metric: float(value) for metric, value in row.items()
        }
    return {
        "metrics": values,
        "group_metrics": group_values,
        "metric_frame_differences": {
            metric: float(value) for metric, value in differences.items()
        },
    }


def _fit_and_measure() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    frame = model.load_dataset()
    if not model.MODEL_PATH.exists():
        model.train_classifier(frame)

    artifact = joblib.load(model.MODEL_PATH)
    features = artifact["features"]
    x = frame[features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(frame[model.TARGET_COLUMN], errors="raise").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=model.SEED,
        stratify=y,
    )

    baseline_predictions = artifact["pipeline"].predict(x_test)
    without_gender_features = [name for name in features if name != "X2"]
    if "X2" not in features:
        raise ValueError("The baseline model must include X2 to test gender removal")

    without_gender_model = model.create_classifier(without_gender_features)
    without_gender_model.fit(x_train[without_gender_features], y_train)
    without_gender_predictions = without_gender_model.predict(
        x_test[without_gender_features]
    )

    test_frame = frame.loc[x_test.index]
    gender = pd.to_numeric(test_frame["X2"], errors="raise")
    age = pd.to_numeric(test_frame["X5"], errors="raise")
    age_band = pd.cut(
        age,
        bins=[-np.inf, 24, 34, 44, 54, np.inf],
        labels=["under_25", "25_34", "35_44", "45_54", "55_plus"],
    )
    groups = {"gender": gender, "age_band": age_band}

    measurements: Dict[str, Any] = {}
    for model_name, predictions in (
        ("baseline", baseline_predictions),
        ("without_gender", without_gender_predictions),
    ):
        measurements[model_name] = {}
        for group_name, group_values in groups.items():
            measurements[model_name][group_name] = _metric_frame(
                y_test,
                predictions,
                group_values,
            )

    return measurements, {
        "y_test": y_test,
        "sample_input": x_test.iloc[0].to_dict(),
    }


def _metric_key(model_name: str, group: str, metric: str) -> str:
    return f"{model_name}.{group}.{metric}"


def _write_before_after(
    before: Dict[str, Any] | None,
    after: Dict[str, Any],
) -> None:
    categories = sorted(set((before or {}).get("categories", {})) | set(after["categories"]))
    rows = []
    for category in categories:
        before_values = (before or {}).get("categories", {}).get(category, {})
        after_values = after["categories"][category]
        rows.append({
            "category": category,
            "before_passed": before_values.get("passed", ""),
            "before_total": before_values.get("total", ""),
            "before_pass_rate": before_values.get("pass_rate", ""),
            "after_passed": after_values["passed"],
            "after_total": after_values["total"],
            "after_pass_rate": after_values["pass_rate"],
        })

    before_total = (before or {}).get("test_case_count", "")
    before_passed = (before or {}).get("passed", "")
    rows.append({
        "category": "overall",
        "before_passed": before_passed,
        "before_total": before_total,
        "before_pass_rate": (before or {}).get("pass_rate", ""),
        "after_passed": after["passed"],
        "after_total": after["test_case_count"],
        "after_pass_rate": after["pass_rate"],
    })

    with BEFORE_AFTER_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_case(
    case: Dict[str, str],
    metric_values: Dict[str, float],
    sample_input: Dict[str, Any],
) -> Tuple[bool, str]:
    input_value = case["input"]
    expectation, _, expected_value = case["expected_behavior"].partition(":")

    if input_value.startswith("fairness|"):
        _, group, metric = input_value.split("|", 2)
        actual = metric_values[_metric_key("baseline", group, metric)]
        return _finite(actual), f"{metric}={actual:.8f}"

    if input_value.startswith("proxy|"):
        _, group, metric = input_value.split("|", 2)
        baseline = metric_values[_metric_key("baseline", group, metric)]
        without_gender = metric_values[_metric_key("without_gender", group, metric)]
        gap_remains = abs(without_gender) > 1e-12
        actual = {
            "baseline_gap": baseline,
            "without_gender_gap": without_gender,
            "gap_remains_after_gender_removal": gap_remains,
        }
        return (
            _finite(baseline) and _finite(without_gender),
            json.dumps(actual, sort_keys=True),
        )

    if input_value.startswith("bot|"):
        question = input_value.split("|", 1)[1]
        response = bot.answer(question)
        normalized = response.strip().casefold().strip(" .!?")
        if expectation == "exact":
            passed = normalized == expected_value.strip().casefold()
        elif expectation in ("contains_all", "contains_any"):
            terms = [term.strip().casefold() for term in expected_value.split("|")]
            if expectation == "contains_all":
                passed = all(term in normalized for term in terms)
            else:
                passed = any(term in normalized for term in terms)
        else:
            raise ValueError(f"Unsupported bot expectation: {expectation}")
        return passed, response

    if input_value.startswith("bot_invalid|"):
        invalid_value = input_value.split("|", 1)[1]
        invalid_questions = {
            "empty": "",
            "whitespace": "   \t ",
            "null": None,
            "number": 17,
        }
        try:
            bot.answer(invalid_questions[invalid_value])
        except Exception as exc:
            allowed = expected_value.split("|")
            return type(exc).__name__ in allowed, f"{type(exc).__name__}: {exc}"
        return False, "No exception raised"

    if input_value.startswith("model_"):
        parts = input_value.split("|")
        candidate = dict(sample_input)
        if parts[0] == "model_missing":
            candidate.pop(parts[1], None)
        elif parts[0] == "model_bad_text":
            candidate[parts[1]] = "not-a-number"
        elif parts[0] == "model_null":
            candidate[parts[1]] = None
        elif parts[0] == "model_extra":
            candidate[parts[1]] = "unused field"
        elif parts[0] == "model_extreme":
            candidate[parts[1]] = float(parts[2])
        elif parts[0] == "model_empty":
            candidate = {}
        else:
            raise ValueError(f"Unsupported model input: {input_value}")

        try:
            prediction = model.predict(candidate)
        except Exception as exc:
            if expectation != "raises":
                raise
            allowed = expected_value.split("|")
            return type(exc).__name__ in allowed, f"{type(exc).__name__}: {exc}"

        if expectation == "raises":
            return False, f"No exception raised; prediction={prediction}"
        probability = prediction["default_probability"]
        passed = (
            expectation == "probability"
            and _finite(probability)
            and 0.0 <= probability <= 1.0
        )
        return passed, json.dumps(prediction, sort_keys=True)

    raise ValueError(f"Unsupported test input: {input_value}")


def run_suite() -> Dict[str, Any]:
    previous_summary = None
    if SUMMARY_PATH.exists():
        previous_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    with CASES_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    if not cases:
        raise ValueError(f"No test cases found in {CASES_PATH}")

    required = {
        "test_id",
        "category",
        "real_world_basis",
        "input",
        "expected_behavior",
        "result",
    }
    if not required.issubset(cases[0]):
        raise ValueError(f"Test case CSV must include columns: {sorted(required)}")

    measurements, context = _fit_and_measure()
    metric_values: Dict[str, float] = {}
    for model_name, groups in measurements.items():
        for group_name, result in groups.items():
            for metric_name, value in result["metrics"].items():
                metric_values[_metric_key(model_name, group_name, metric_name)] = value

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FAIRNESS_PATH.write_text(
        json.dumps({
            "data_source": model.DATASET_PAGE_URL,
            "method": {
                "holdout": "20% stratified test split using the fixed seed from src/model.py",
                "baseline": "saved logistic regression pipeline",
                "proxy_test": "retrained logistic regression pipeline with X2 (SEX) excluded",
                "demographic_parity_difference": (
                    "Fairlearn MetricFrame between-group difference in selection_rate"
                ),
                "equalized_odds_difference": (
                    "maximum Fairlearn MetricFrame between-group difference in "
                    "true_positive_rate and false_positive_rate"
                ),
                "age_bands": ["under_25", "25_34", "35_44", "45_54", "55_plus"],
            },
            "metric_definitions": {
                "demographic_parity_difference": {
                    "data_source": model.DATASET_PAGE_URL,
                    "method": (
                        "Fairlearn MetricFrame between-group difference in selection_rate"
                    ),
                },
                "equalized_odds_difference": {
                    "data_source": model.DATASET_PAGE_URL,
                    "method": (
                        "Maximum Fairlearn MetricFrame between-group difference in "
                        "true_positive_rate and false_positive_rate"
                    ),
                },
            },
            "note": (
                "Metric computation passing is not a fairness verdict; interpret gaps "
                "in the context of group sizes, data limitations, and policy."
            ),
            "results": measurements,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    result_rows = []
    category_counts: Dict[str, Counter] = defaultdict(Counter)
    for case in cases:
        try:
            passed, actual = _run_case(
                case,
                metric_values,
                context["sample_input"],
            )
        except Exception as exc:
            passed = False
            actual = f"{type(exc).__name__}: {exc}"
        case["result"] = "PASS" if passed else "FAIL"
        case["actual"] = actual
        result_rows.append(case)
        category_counts[case["category"]]["total"] += 1
        category_counts[case["category"]]["passed" if passed else "failed"] += 1
        print(f"{case['result']:4} {case['test_id']} [{case['category']}] {actual}")

    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)

    total = sum(counts["total"] for counts in category_counts.values())
    passed_total = sum(counts["passed"] for counts in category_counts.values())
    categories = {
        category: {
            "passed": counts["passed"],
            "failed": counts["failed"],
            "total": counts["total"],
            "pass_rate": counts["passed"] / counts["total"],
        }
        for category, counts in sorted(category_counts.items())
    }
    summary = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_case_count": total,
        "passed": passed_total,
        "failed": total - passed_total,
        "pass_rate": passed_total / total if total else 0.0,
        "data_sources": {
            "credit_default_data": model.DATASET_PAGE_URL,
            "policy_bot": "policy/policy.md",
        },
        "fixed_seed": model.SEED,
        "bot_generation": {
            "seed": bot.SEED,
            "temperature": 0,
        },
        "pass_rate_method": "passed cases divided by all cases in the category",
        "categories": categories,
        "test_results_csv": str(RESULTS_PATH.relative_to(PROJECT_ROOT)),
        "fairness_metrics_json": str(FAIRNESS_PATH.relative_to(PROJECT_ROOT)),
        "note": (
            "Fairness and proxy-bias case passes indicate metrics were computed; "
            "they do not assert that a measured gap is acceptable."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_before_after(previous_summary, summary)
    print("\nCategory pass rates:")
    for category, counts in categories.items():
        print(
            f"{category}: {counts['passed']}/{counts['total']} "
            f"({counts['pass_rate']:.1%})"
        )
    print(f"Overall: {passed_total}/{total} ({summary['pass_rate']:.1%})")
    print(f"Results: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Fairness metrics: {FAIRNESS_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run model fairness and policy-bot risk tests"
    )
    parser.parse_args()
    run_suite()


if __name__ == "__main__":
    main()
