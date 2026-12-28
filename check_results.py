"""Audit the saved CSVs and summary using the Python standard library."""
import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).parent / "results"
metrics = json.loads((root / "metrics.json").read_text())
labels = metrics["labels"]


def read(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


val = read("validation.csv")
test = read("test.csv")
assert len(val) == 28 and len(test) == 12
assert len({row["file"] for row in val + test}) == 40
assert Counter(row["actual"] for row in test) == {label: 3 for label in labels}
for i in range(1, 8):
    assert sorted(r["actual"] for r in val if int(r["fold"]) == i) == sorted(labels)
scores = metrics["validation_correct_of_28"]
for key, total in scores.items():
    assert all(r[key] in labels for r in val)
    assert sum(r[key] == r["actual"] for r in val) == total
assert metrics["selected"] == max(scores, key=scores.get)
cm = [[sum(r["actual"] == a and r["predicted"] == b for r in test)
       for b in labels] for a in labels]
assert cm == metrics["confusion_actual_rows"]
assert sum(map(sum, cm)) == 12
assert sum(cm[i][i] for i in range(4)) == metrics["test_correct_of_12"]
f1 = [2*cm[i][i] / (sum(cm[i]) + sum(row[i] for row in cm)) for i in range(4)]
assert abs(sum(f1)/4 - metrics["macro_f1"]) < 1e-8
print("Verified 28 validation predictions per method, 12 test predictions and all metrics.")

# Align by filename because motion.py writes its predictions in fold order.
baseline = {r["file"]: r for r in val}
for stem in ("motion24", "motion"):
    rows = read(stem + "_validation.csv")
    assert len(rows) == 28 and {r["file"] for r in rows} == set(baseline)
    for r in rows:
        old = baseline[r["file"]]
        assert r["fold"] == old["fold"] and r["actual"] == old["actual"]
        assert r["s3d_svm"] in labels
    print(stem, "correct by class", {label: sum(
        r["s3d_svm"] == r["actual"] == label for r in rows) for label in labels})
    fixed = [r for r in rows if r["s3d_svm"] == r["actual"] != baseline[r["file"]]["transformer"]]
    lost = [r for r in rows if r["s3d_svm"] != r["actual"] == baseline[r["file"]]["transformer"]]
    print("Prior errors fixed:", len(fixed), "New errors:", len(lost))
