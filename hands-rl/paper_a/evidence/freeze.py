from pathlib import Path
import json

r = Path("runs")
z = []
reviews = []
for i in range(1, 21):
    a = json.load(open(r / f"r{i}.json"))
    assert a["i"] == i
    z.append(a)
    reviews.append(
        (r / f"review{i}.md").read_text() + "\n~~~json\n" + json.dumps(a["c"]) + "\n~~~"
    )
winner = max(z, key=lambda v: v["rank"][1])
print(winner)
Path("lock.json").write_text(json.dumps(winner, indent=2))
Path("reviews.md").write_text("\n\n".join(reviews))
