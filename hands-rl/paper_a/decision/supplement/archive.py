"""Read both public Git snapshots, not untracked working data."""

import csv, subprocess as sp, hashlib, json, io, zipfile, re, collections, posixpath
from pathlib import Path

out = Path(__file__).resolve().parent
csv.field_size_limit(100000000)


def save(file, head, rows):
    with (out / file).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


files = []
group = collections.defaultdict(collections.Counter)
sums = []
reports = []
for repo, folder, rev, prefix in [
    ("Aitachi-Hand", Path("../../.."), "7bce5c6", "hands-rl"),
    (
        "Reinforcement-Learning-Policy",
        Path.home() / "Reinforcement-Learning-Policy",
        "a4c9d3c",
        ".",
    ),
]:
    git = ["git", "-C", str(folder)]
    sha = sp.check_output(git + ["rev-parse", rev]).decode().strip()
    proc = sp.Popen(git + ["cat-file", "--batch"], stdin=sp.PIPE, stdout=sp.PIPE)
    digest = {}
    variants = {}
    manifests = []
    for line in (
        sp.check_output(git + ["ls-tree", "--full-tree", "-rz", sha, "--", prefix])
        .decode()
        .split("\0")
    ):
        if not line:
            continue
        meta, path = line.split("\t", 1)
        oid = meta.split()[-1]
        proc.stdin.write((oid + "\n").encode())
        proc.stdin.flush()
        obj, kind, size = proc.stdout.readline().split()
        data = proc.stdout.read(int(size))
        assert proc.stdout.read(1) == b"\n" and obj.decode() == oid
        digest[path] = hashlib.sha256(data).hexdigest()
        if path.endswith((".md", ".json", ".py", ".html")):
            lf = data.replace(b"\r\n", b"\n")
            variants[path] = {
                hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(): "crlf",
                hashlib.sha256(
                    lf.removesuffix(b"\n") + b"\r\n"
                ).hexdigest(): "final_crlf",
            }
        name = Path(path)
        ext = name.suffix.lower()
        area = "/".join(
            path.split("/")[
                : 3
                if path.startswith("hands-rl/paper_a/")
                else 2
                if repo == "Aitachi-Hand"
                else 1
            ]
        )
        g = group[(repo, area)]
        g["files"] += 1
        g[ext] += 1
        status = "indexed"
        count = bad = 0
        try:
            if name.name == "SHA256SUMS":
                manifests.append((path, data.decode()))
            if ext == ".csv":
                it = csv.reader(io.StringIO(data.decode("utf-8-sig")))
                fields = next(it, [])
                for row in it:
                    if not row:
                        continue
                    count += 1
                    bad += int(len(row) != len(fields))
                status = "width_review" if bad else "parsed"
                g["rows"] += count
            elif ext in [".json", ".jsonl"]:
                if ext == ".json":
                    json.loads(data)
                else:
                    for ln in data.splitlines():
                        if ln.strip():
                            json.loads(ln)
                            count += 1
                status = "parsed"
            elif ext == ".npz":
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if z.testzip() is not None:
                        raise ValueError("CRC")
                    count = len(z.namelist())
                status = "crc_ok"
            elif ext == ".md":
                s = data.decode("utf-8-sig")
                headings = re.findall(r"^#{1,4} (.+)$", s, re.M)
                count = len(headings)
                reports.append([repo, area, path, " | ".join(headings)[:1600]])
                status = "headings"
        except Exception as e:
            status = "review_" + type(e).__name__
        if "review" in status:
            g["review"] += 1
        files.append([repo, sha, area, path, oid, len(data), status, count, bad])
    proc.stdin.close()
    assert proc.wait() == 0
    for path, txt in manifests:
        for ln in txt.splitlines():
            if not ln.strip():
                continue
            m = re.match(r"([0-9a-f]{64})\s+\*?(.+)", ln)
            if not m:
                sums.append([repo, path, ln[:80], "unknown_format"])
                continue
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(path), m[2]))
            sums.append(
                [
                    repo,
                    path,
                    rel,
                    "ok"
                    if digest.get(rel) == m[1]
                    else "absent"
                    if rel not in digest
                    else variants.get(rel, {}).get(m[1], "different"),
                ]
            )
save("files.csv", "repo revision area file git_blob bytes status entries uneven", files)
save("checksums.csv", "repo manifest file result", sums)
save("reports.csv", "repo area file headings", reports)
save(
    "areas.csv",
    "repo area files csv rows json npz pdf md py review",
    [
        [
            *k,
            *[
                g[x]
                for x in [
                    "files",
                    ".csv",
                    "rows",
                    ".json",
                    ".npz",
                    ".pdf",
                    ".md",
                    ".py",
                    "review",
                ]
            ],
        ]
        for k, g in sorted(group.items())
    ],
)
print(
    len(files),
    len(reports),
    collections.Counter(z[6] for z in files),
    collections.Counter(z[-1] for z in sums),
)
print(sum(g["rows"] for g in group.values()))
