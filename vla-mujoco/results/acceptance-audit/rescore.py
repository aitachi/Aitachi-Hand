"""Regrade archived test trajectories. Run with Python 3, no retraining."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent
groups = defaultdict(list)
with (folder.parent / "tactile/evaluation.csv").open() as source:
    for row in csv.DictReader(source):
        light = row["instruction"] == "轻握并限制指尖压力"
        assert light or row["instruction"] == "牢固夹持以抵抗扰动"
        contact_ok = float(row["peak_tip_N"]) <= 12 if light else float(row["multi_fraction"]) >= .90
        for limit in (60, 50, 40, 30, 20):
            passed = not int(row["dropped"]) and float(row["max_drift_mm"]) < limit and contact_ok
            if limit == 60:
                assert passed == bool(int(row["success"]))
            key = row["method"], row["ablation"], row["instruction"], limit
            groups[key].append((row["seed"], passed, float(row["peak_tip_N"])))
with (folder / "summary.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["method","ablation","instruction","drift_limit_mm","initial_states","passed","policy_rows","mean_peak_N"])
    for key, rows in sorted(groups.items()):
        writer.writerow([*key, len({r[0] for r in rows}),sum(r[1] for r in rows),len(rows),round(mean(r[2] for r in rows),3)])
