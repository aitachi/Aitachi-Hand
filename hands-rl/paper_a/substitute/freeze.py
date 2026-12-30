from pathlib import Path
import json

r = Path("runs")
z = []
for i in range(1, 21):
    assert (r / f"review{i}.md").is_file()
    a = json.load(open(r / f"r{i}.json"))
    assert a["i"] == i
    z.append(a)
winner = max(z, key=lambda v: v["rank"])
print(winner)
Path("lock.json").write_text(json.dumps(winner, indent=2))
Path("reviews.md").write_text(
    "\n\n".join(
        (r / f"review{i}.md").read_text()
        + "\n~~~json\n"
        + json.dumps(z[i - 1]["c"])
        + "\n~~~\n"
        for i in range(1, 21)
    )
)
