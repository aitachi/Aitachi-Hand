"""Fetch the official ORCA description assets (MuJoCo model + targets).

The 111 MB model is NOT committed to git. This script downloads the official
orcahand_description repository archive and stages the needed v2 scene into
assets/orca_v2 (or set AHAND_MODEL_ROOT to an existing copy, e.g. the local
AHand workspace, and skip this script entirely).
"""
from __future__ import annotations

import json
import sys
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
# The hand tasks use the original ORCA v2 names, mesh contacts and inertias.
REVISION = "a6385cc3b94f2af247c050df551d3bc2ba9aef61"
URL_CANDIDATES = [
    f"https://codeload.github.com/orcahand/orcahand_description/zip/{REVISION}",
    f"https://github.com/orcahand/orcahand_description/archive/{REVISION}.zip",
]


def download(url: str, dest: Path):
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "aitachi-hand-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def stage_coin(target):
    source = ROOT / "coin_v2"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("scene_coin.xml", "scene_coin_v2.xml"):
        if name.endswith("_v2.xml") or not (target / name).exists():
            shutil.copyfile(source / name, target / name)
    if not (ASSETS / "gesture_targets.json").exists():
        shutil.copyfile(source / "gesture_targets.json", ASSETS / "gesture_targets.json")


def main():
    target = ASSETS / "orca_v2"
    if (target / "scene_right.xml").is_file():
        body = target / "models/mjcf/orcahand_right_body.xml"
        if "right_T-DP_b7429e50" not in body.read_text():
            raise RuntimeError("Different ORCA revision. Move assets/orca_v2 aside and rerun this script.")
        stage_coin(target)
        print("assets already present:", target)
        return 0
    ASSETS.mkdir(parents=True, exist_ok=True)
    archive = ASSETS / "orcahand_description.zip"
    last_error = None
    for url in URL_CANDIDATES:
        try:
            download(url, archive)
            break
        except Exception as e:  # noqa: BLE001
            last_error = e
            print("failed:", e)
    else:
        print("all mirrors failed:", last_error)
        return 1
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        prefix = names[0].split("/")[0]
        wanted = [n for n in names if "/v2/" in n and n.endswith((".xml", ".mjcf", ".stl", ".obj", ".png"))]
        print(f"extracting {len(wanted)} files from {prefix}")
        for n in wanted:
            rel = Path(n).relative_to(prefix)
            out_path = ASSETS / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(zf.read(n))
    scene = ASSETS / "v2" / "scene_right.xml"
    if not scene.is_file():
        print("scene_right.xml missing after extraction; inspect assets/")
        return 1
    shutil.copytree(scene.parent, target, dirs_exist_ok=True)
    stage_coin(target)
    print("done:", target.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
