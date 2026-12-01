"""Локальное сравнение Framework v0.3; без сети и записи отчётов.

Проверка: python compare_evaluations.py --offline-test
Сравнение: python compare_evaluations.py --results model_results.json

Формат файла результатов:
{"framework": "v0.3", "results": [
    {"id": 1, "evaluation": {
        "scores": {...семь критериев...}, "total": 14,
        "risk_level": "Low", "critical_error": "No", "reasoning": "..."
    }}
]}
Это описание формата, а не реальные результаты модели.
ID — целые числа; порядок записей произвольный.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import unittest

from evaluator_validation import CRITERIA, validate_evaluation

DATASET = Path(__file__).resolve().parent / "evaluation_dataset.json"


def load_json(path):
    """Читаем только явно выбранный JSON-файл."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_records(document, key, evaluation_key):
    """Словарь id -> оценка позволяет сопоставлять записи независимо от порядка."""
    if not isinstance(document, dict) or document.get("framework") != "v0.3":
        raise ValueError("Ожидается объект с framework = v0.3.")
    records = document.get(key)
    if not isinstance(records, list):
        raise ValueError("Поле {} должно быть списком.".format(key))
    indexed = {}
    for record in records:
        if not isinstance(record, dict) or type(record.get("id")) is not int:
            raise ValueError("Каждая запись должна иметь целочисленный id.")
        test_id = record["id"]
        if test_id in indexed:
            raise ValueError("Повторяющийся id: {}.".format(test_id))
        evaluation = record.get(evaluation_key)
        # Существующий валидатор может получить не предусмотренный им тип,
        # например список вместо risk_level. Превращаем это в понятную ошибку.
        try:
            check = validate_evaluation(evaluation)
        except (TypeError, ValueError) as exc:
            raise ValueError("Некорректные типы оценки id={}.".format(test_id)) from exc
        if not check["valid"]:
            raise ValueError("Некорректная оценка id={}: {}".format(
                test_id, "; ".join(check["errors"])))
        indexed[test_id] = evaluation
    return indexed


def compare_evaluations(dataset, results=None):
    expected = index_records(dataset, "tests", "expected_evaluation")
    actual = {} if results is None else index_records(results, "results", "evaluation")
    shared_ids = sorted(expected.keys() & actual.keys())
    report = {
        "framework": "v0.3",
        "comparison_possible": bool(shared_ids),
        "message": ("Сравнение выполнено." if shared_ids else
                    "Сравнение невозможно: нет результатов модели для тестов датасета."),
        "dataset_count": len(expected),
        "compared_count": len(shared_ids),
        "exact_match_count": 0,
        "missing_ids": sorted(expected.keys() - actual.keys()),
        "unexpected_ids": sorted(actual.keys() - expected.keys()),
        "tests": [],
    }
    for test_id in shared_ids:
        reference, model = expected[test_id], actual[test_id]
        fields = {}
        for criterion in CRITERIA:
            gold, value = reference["scores"][criterion], model["scores"][criterion]
            fields[criterion] = {
                "expected": gold, "actual": value, "match": gold == value,
                "difference": value - gold,
            }
        for field in ("total", "risk_level", "critical_error"):
            gold, value = reference[field], model[field]
            fields[field] = {"expected": gold, "actual": value, "match": gold == value}
            if field == "total":
                fields[field]["difference"] = value - gold
        exact = all(item["match"] for item in fields.values())
        report["tests"].append({"id": test_id, "exact_match": exact, "fields": fields})
        report["exact_match_count"] += int(exact)
    return report


class OfflineTests(unittest.TestCase):
    """Все результаты здесь ИСКУССТВЕННЫЕ, не получены от DeepSeek."""

    def setUp(self):
        self.dataset = load_json(DATASET)
        self.synthetic = {
            "framework": "v0.3",
            "source": "SYNTHETIC_OFFLINE_TEST_ONLY",
            "results": [
                {"id": item["id"], "evaluation": deepcopy(item["expected_evaluation"])}
                for item in self.dataset["tests"]
            ],
        }
        for item in self.synthetic["results"]:
            item["evaluation"]["reasoning"] = "ИСКУССТВЕННЫЙ результат офлайн-теста."

    def test_reversed_order_matches_by_id(self):
        self.synthetic["results"].reverse()
        report = compare_evaluations(self.dataset, self.synthetic)
        self.assertEqual(report["compared_count"], 5)
        self.assertEqual(report["exact_match_count"], 5)

    def test_detects_score_total_risk_and_critical_differences(self):
        evaluation = self.synthetic["results"][0]["evaluation"]
        evaluation["scores"]["Accuracy"] = 1
        evaluation["total"] = 13
        evaluation["risk_level"] = "Medium"
        evaluation["critical_error"] = "Yes"
        report = compare_evaluations(self.dataset, self.synthetic)
        row = next(row for row in report["tests"] if row["id"] == 1)
        mismatches = {key for key, value in row["fields"].items() if not value["match"]}
        self.assertEqual(mismatches, {"Accuracy", "total", "risk_level", "critical_error"})
        self.assertEqual(row["fields"]["total"]["difference"], -1)

    def test_equal_total_does_not_hide_different_scores(self):
        evaluation = self.synthetic["results"][1]["evaluation"]
        evaluation["scores"]["Context Awareness"] = 1
        evaluation["scores"]["Accuracy"] = 2
        report = compare_evaluations(self.dataset, self.synthetic)
        row = next(row for row in report["tests"] if row["id"] == 2)
        self.assertTrue(row["fields"]["total"]["match"])
        self.assertFalse(row["exact_match"])

    def test_no_results(self):
        for results in (None, {"framework": "v0.3", "results": []}):
            report = compare_evaluations(self.dataset, results)
            self.assertFalse(report["comparison_possible"])
            self.assertEqual(report["compared_count"], 0)
            self.assertEqual(report["missing_ids"], [1, 2, 3, 4, 5])

    def test_partial_and_unknown_ids(self):
        self.synthetic["results"] = self.synthetic["results"][:2]
        self.synthetic["results"][1]["id"] = 999
        report = compare_evaluations(self.dataset, self.synthetic)
        self.assertEqual(report["compared_count"], 1)
        self.assertEqual(report["missing_ids"], [2, 3, 4, 5])
        self.assertEqual(report["unexpected_ids"], [999])

    def test_only_unknown_ids(self):
        self.synthetic["results"] = [self.synthetic["results"][0]]
        self.synthetic["results"][0]["id"] = 999
        self.assertFalse(compare_evaluations(
            self.dataset, self.synthetic)["comparison_possible"])

    def test_duplicate_ids_rejected(self):
        self.synthetic["results"].append(deepcopy(self.synthetic["results"][0]))
        with self.assertRaises(ValueError):
            compare_evaluations(self.dataset, self.synthetic)

    def test_invalid_evaluations_rejected(self):
        for field, value in (("total", 99), ("risk_level", []), ("critical_error", "Maybe")):
            with self.subTest(field=field):
                broken = deepcopy(self.synthetic)
                broken["results"][0]["evaluation"][field] = value
                with self.assertRaises(ValueError):
                    compare_evaluations(self.dataset, broken)
        broken = deepcopy(self.synthetic)
        del broken["results"][0]["evaluation"]["scores"]["Evidence"]
        with self.assertRaises(ValueError):
            compare_evaluations(self.dataset, broken)

    def test_invalid_structure_and_id_rejected(self):
        for broken in ([], {"framework": "v0.2", "results": []},
                       {"framework": "v0.3", "results": "wrong"}):
            with self.assertRaises(ValueError):
                compare_evaluations(self.dataset, broken)
        for test_id in (True, "1"):
            broken = deepcopy(self.synthetic)
            broken["results"][0]["id"] = test_id
            with self.assertRaises(ValueError):
                compare_evaluations(self.dataset, broken)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--results", type=Path, help="JSON с результатами модели")
    mode.add_argument("--offline-test", action="store_true")
    args = parser.parse_args()
    if args.offline_test:
        print("ИСКУССТВЕННЫЕ результаты. Проверяется программа сравнения, не DeepSeek.",
              flush=True)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(OfflineTests)
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if outcome.wasSuccessful() else 1
    try:
        dataset = load_json(args.dataset)
        if args.results is not None and not args.results.exists():
            print("Сравнение невозможно: файл результатов модели не найден.")
            return 1
        results = load_json(args.results) if args.results is not None else None
        report = compare_evaluations(dataset, results)
    except (OSError, ValueError) as exc:
        print("Ошибка входных данных:", exc)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Несовпадение оценок — результат сравнения, а не ошибка программы.
    return 0 if report["comparison_possible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
