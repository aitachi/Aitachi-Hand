"""Append one completed round to the ledger. No training can be launched here."""

from pathlib import Path
import json, csv, hashlib, sys, datetime

i = int(sys.argv[1])
path = Path("ledger.jsonl")
prev = path.read_text(encoding="utf8").splitlines() if path.exists() else []
assert i == len(prev) + 1 and len(sys.argv) == 3
rows = list(csv.DictReader(open(f"r{i:02}_stats.csv")))
if i == 1:
    assert len(rows) == 6
    outcome = " | ".join(
        z["task"] + " " + z["algo"] + " " + format(float(z["diff"]), "+.3f")
        for z in rows
    )
else:
    cfg = json.loads(Path(f"r{i:02}.json").read_text(encoding="utf8"))
    (z,) = [
        z
        for z in rows
        if z["task"] == "mean" and z["ref"] == cfg.get("reference", "full")
    ]
    outcome = "{} vs {} {:+.6f} [{:+.6f}, {:+.6f}]".format(
        z["target"], z["ref"], *[float(z[k]) for k in ["diff", "low", "high"]]
    )
fields = {
    "round": i,
    "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "outcome": outcome,
    "review": sys.argv[2],
}
for f in [
    f"r{i:02}.csv",
    f"r{i:02}_stats.csv",
    f"r{i:02}.md" if i == 1 else f"r{i:02}.json",
    "deep.py"
    if i == 1
    else (
        "solver_r02.py"
        if i == 2
        else (
            "solver_r03.py"
            if i <= 5
            else (
                "solver_r06.py"
                if i <= 8
                else (
                    "solver_r09.py"
                    if i <= 11
                    else (
                        "solver_r12.py"
                        if i <= 14
                        else ("solver_r15.py" if i <= 17 else "solver.py")
                    )
                )
            )
        )
    ),
]:
    fields[f] = hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
with path.open("a", encoding="utf8", newline="") as f:
    f.write(json.dumps(fields, ensure_ascii=False) + "\n")
print(i, outcome)
