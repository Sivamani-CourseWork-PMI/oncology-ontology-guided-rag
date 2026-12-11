import csv
from collections import defaultdict

INPUT = "processed_data/precision_at_3_labels_template.csv"
OUTPUT = "processed_data/precision_at_3_summary.csv"

groups = defaultdict(list)
with open(INPUT, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        label = row["relevant_1_or_0"].strip()
        if label not in {"0", "1"}:
            raise ValueError(
                f"Missing/invalid relevance label for "
                f"{row['question_id']} {row['method']} rank {row['rank']}"
            )
        groups[(row["method"], row["question_id"])].append(int(label))

rows = []
for (method, qid), labels in sorted(groups.items()):
    if len(labels) != 3:
        raise ValueError(f"{method} {qid}: expected 3 labels, got {len(labels)}")
    rows.append({
        "method": method,
        "question_id": qid,
        "relevant_count": sum(labels),
        "Precision@3": sum(labels) / 3
    })

methods = sorted({r["method"] for r in rows})
summary = []
for method in methods:
    vals = [r["Precision@3"] for r in rows if r["method"] == method]
    summary.append({
        "method": method,
        "questions": len(vals),
        "mean_Precision@3": sum(vals) / len(vals)
    })

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["method", "questions", "mean_Precision@3"])
    writer.writeheader()
    writer.writerows(summary)

print("Mean Precision@3 by method")
for row in summary:
    print(f"{row['method']:10s} {row['mean_Precision@3']:.4f}")
print("Saved:", OUTPUT)
