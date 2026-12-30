"""Independently audit the exported benchmark artifacts without retraining."""
import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require_close(actual, expected, label):
    if not isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-9):
        raise AssertionError(f"{label}: {actual} != {expected}")


def main():
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    with (RESULTS / "split_manifest.csv").open(newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    with (RESULTS / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))
    classes = metrics["classes"]
    groups = defaultdict(set)
    for r in manifest:
        groups[r["split"]].add(int(r["motor_id"]))
    assert len(manifest) == sum(metrics["windows"].values()) == 3200
    assert len(set.union(*groups.values())) == sum(map(len, groups.values())) == 80
    assert dict(Counter(r["split"] for r in manifest)) == metrics["windows"]
    assert {s: len(g) for s, g in groups.items()} == metrics["motors"]
    for s, group in groups.items():
        counts = Counter((int(r["motor_id"]), int(r["label"])) for r in manifest if r["split"] == s)
        assert counts == Counter({(mid, label): 8 for mid in group for label in range(5)})
    winner = max(metrics["models"], key=lambda n: metrics["models"][n]["validation"]["macro_f1"])
    assert winner == metrics["selected_model"]
    result = {"status": "PASS", "scope": "Saved-artifact integrity; synthetic benchmark only",
              "motor_ids": 80, "windows": 3200, "features": metrics["feature_count"],
              "selected_model": winner, "confidence_threshold": metrics["threshold"], "splits": {}}
    for split in ("test", "shifted_test"):
        rows = [r for r in predictions if r["split"] == split]
        source = [r for r in manifest if r["split"] == split]
        assert len(rows) == len(source) == 600
        cm = [[0 for _ in classes] for _ in classes]
        accepted = accepted_correct = correct = 0
        for r, m in zip(rows, source):
            assert r["motor_id"] == m["motor_id"] and r["actual"] == classes[int(m["label"])]
            p = [float(r[f"p_{i}"]) for i in range(len(classes))]
            require_close(sum(p), 1.0, "probability sum")
            assert all(0 <= v <= 1 for v in p)
            i = max(range(len(p)), key=p.__getitem__)
            actual = classes.index(r["actual"])
            assert r["predicted"] == classes[i]
            require_close(float(r["confidence"]), p[i], "confidence")
            take = p[i] >= metrics["threshold"]
            assert take == (r["accepted"] == "True")
            cm[actual][i] += 1
            correct += actual == i
            accepted += take
            accepted_correct += take and actual == i
        f1 = []
        for i in range(len(classes)):
            tp = cm[i][i]
            denom = sum(cm[i]) + sum(row[i] for row in cm)
            f1.append(2 * tp / denom if denom else 0.0)
        saved = metrics["models"][winner][split]
        selective = metrics["selective"][split]
        assert cm == saved["confusion"] and accepted == selective["accepted"]
        require_close(correct / len(rows), saved["accuracy"], "accuracy")
        require_close(sum(f1) / len(f1), saved["macro_f1"], "macro F1")
        require_close(accepted / len(rows), selective["coverage"], "coverage")
        require_close(accepted_correct / accepted, selective["accepted_accuracy"], "accepted accuracy")
        result["splits"][split] = {
            "windows_checked": len(rows), "accuracy": correct / len(rows),
            "macro_f1": sum(f1) / len(f1), "accepted": accepted,
            "coverage": accepted / len(rows), "accepted_accuracy": accepted_correct / accepted,
        }
    (RESULTS / "artifact_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
