"""Generate a human-readable task CSV from the RoboColiseum II platform report."""
import csv
import io
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "website" / "robocoliseum"
DIMENSIONS = {
    "dexmanip": "Dexterous manipulation",
    "finemanip": "Precision manipulation",
    "wbc": "Whole-body coordination",
    "crsemb": "Cross-embodiment transfer",
}


def build():
    report = json.loads((ROOT / "official-report.json").read_text(), parse_float=Decimal)
    # Only use public catalog titles and robot labels. All numbers come from the report.
    with (ROOT / "tasks.csv").open(encoding="utf-8", newline="") as f:
        labels = {r["task"]: (r["title"], r["robot"]) for r in csv.DictReader(f)}
    labels["g2crsb90d_wbc_sending_food"] = ("Sending food", "G2 90D")
    n = max(len(task["score"]) for task in report["tasks"].values())
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["task_id", "dimension", "task", "robot", "total", "score_100",
                     *(f"stage_{i + 1}" for i in range(n))])
    rows = []
    for task_id, task in report["tasks"].items():
        dimension = DIMENSIONS[task_id.split("_", 2)[1]]
        title, robot = labels[task_id]
        stages = task["score"]
        total = task["total"]
        rows.append([task_id, dimension, title, robot, total, f"{100 * total:.2f}",
                     *stages, *([""] * (n - len(stages)))])
    writer.writerows(sorted(rows, key=lambda row: row[1:4]))
    return out.getvalue()


if __name__ == "__main__":
    (ROOT / "official-tasks.csv").write_text(build(), encoding="utf-8")
