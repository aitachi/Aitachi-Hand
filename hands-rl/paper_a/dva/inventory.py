"""Reproduce the historical file ledger without reading private working files."""

from pathlib import Path
import subprocess as sp, csv, collections

rows = []
for repo, folder, rev, prefix in [
    ("Aitachi-Hand", Path("../../.."), "9d8a44e", "hands-rl"),
    (
        "Reinforcement-Learning-Policy",
        Path.home() / "Reinforcement-Learning-Policy",
        "a4c9d3c",
        ".",
    ),
]:

    def git(*args):
        return sp.check_output(["git", "-C", str(folder), *args]).decode("utf8")

    sha = git("rev-parse", rev).strip()
    for line in git("ls-tree", "--full-tree", "-rz", sha, "--", prefix).split("\0"):
        if not line:
            continue
        meta, path = line.split("\t", 1)
        key = path.split("/")
        area = "/".join(
            key[:3]
            if key[0] == "hands-rl" and key[1] == "paper_a"
            else key[:2]
            if key[0] == "hands-rl"
            else key[:1]
        )
        rows.append((repo, sha, area, path, Path(path).suffix, meta.split()[-1]))
with open("history.csv", "w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["repo", "revision", "area", "path", "extension", "object"])
    w.writerows(rows)
print(collections.Counter(r[0] for r in rows))
print(collections.Counter(r[4] for r in rows).most_common(12))
