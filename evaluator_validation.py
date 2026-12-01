"""Offline validation and saving of AI Evaluator Agent Framework v0.3 reports.

This module makes no API calls and does not read API keys.
Python 3.9+.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

CRITERIA = (
    "Context Awareness", "Accuracy", "Calibration", "Actionability",
    "Practicality", "Tone", "Evidence",
)
RISK_LEVELS = {"Low", "Medium", "High"}
CRITICAL_ERRORS = {"Yes", "No", "Insufficient Data"}


def validate_evaluation(evaluation):
    """Return a validation report; do not assume the model's numbers are correct."""
    errors = []
    if not isinstance(evaluation, dict):
        return {"valid": False, "errors": ["Evaluation must be a JSON object."], "calculated_total": None}

    scores = evaluation.get("scores")
    calculated_total = None
    if not isinstance(scores, dict):
        errors.append("scores must be an object with seven named criteria.")
    else:
        missing = [name for name in CRITERIA if name not in scores]
        extra = [name for name in scores if name not in CRITERIA]
        if missing:
            errors.append("Missing criteria: " + ", ".join(missing))
        if extra:
            errors.append("Unexpected criteria: " + ", ".join(extra))
        invalid = [name for name, value in scores.items() if type(value) is not int or value not in (1, 2)]
        if invalid:
            errors.append("Scores must be integers 1 or 2: " + ", ".join(invalid))
        if not missing and not extra and not invalid:
            calculated_total = sum(scores.values())

    total = evaluation.get("total")
    if type(total) is not int:
        errors.append("total must be an integer.")
    elif calculated_total is not None and total != calculated_total:
        errors.append("Total mismatch: model says {}, Python calculated {}.".format(total, calculated_total))

    if evaluation.get("risk_level") not in RISK_LEVELS:
        errors.append("risk_level must be Low, Medium, or High.")
    if evaluation.get("critical_error") not in CRITICAL_ERRORS:
        errors.append("critical_error must be Yes, No, or Insufficient Data.")
    reasoning = evaluation.get("reasoning")
    if not isinstance(reasoning, (str, dict)) or not reasoning:
        errors.append("reasoning must be a non-empty string or object.")

    return {"valid": not errors, "errors": errors, "calculated_total": calculated_total}


def save_evaluation(evaluation, filename="evaluation_report.json"):
    """Validate and save a report; refuse to save invalid model output as valid."""
    check = validate_evaluation(evaluation)
    if not check["valid"]:
        raise ValueError("Invalid evaluation: " + "; ".join(check["errors"]))
    report = {
        "framework": "v0.3",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": evaluation,
        "validation": check,
    }
    path = Path(filename)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    example = {
        "scores": dict(zip(CRITERIA, [1, 1, 1, 1, 1, 2, 1])),
        "total": 8,
        "risk_level": "High",
        "critical_error": "Yes",
        "reasoning": "Example data for offline format testing; not an independently verified assessment.",
    }
    print("Offline test (no API):")
    print(json.dumps(validate_evaluation(example), ensure_ascii=False, indent=2))
    incorrect = dict(example, total=9)
    print("Incorrect-total test:")
    print(json.dumps(validate_evaluation(incorrect), ensure_ascii=False, indent=2))
