import json
from hashlib import sha256
from pathlib import Path

R = Path("runs")


def digest(p):
    x = p.read_bytes()
    return sha256(x if p.suffix == ".npz" else x.replace(b"\r\n", b"\n")).hexdigest()


def verify():
    z = json.loads(Path("lock.json").read_text())
    for name, h in z["files"].items():
        assert digest(Path(name)) == h, name
    return z["winner"]


if __name__ == "__main__":
    from train import rank

    items = [json.loads((R / f"fit{i}.json").read_text()) for i in range(1, 21)]
    k = max(items, key=rank)["i"]
    files = [
        Path(p)
        for p in [
            "train.py",
            "protocol.md",
            "../recheck/delay.py",
            "../contact_value/servo.py",
            "lock.py",
        ]
    ]
    for i in range(1, 21):
        files.extend([R / f"fit{i}.json", R / f"review{i}.md", R / f"net{i}.npz"])
    with open("lock.json", "x") as f:
        json.dump(
            {"winner": k, "files": {p.as_posix(): digest(p) for p in files}},
            f,
            indent=2,
        )
    print(verify())
