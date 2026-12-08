"""Offline installer: unpack torch cu126 + NVIDIA runtime wheels (already
downloaded from the wen02 relay) into a venv site-packages. No pip needed.

Usage: python unpack_local_wheels.py <site-packages-dir> <wheels-dir>
"""
import glob
import os
import shutil
import sys
import zipfile


def main(sp_dir: str, wheels_dir: str):
    torch_wheel = glob.glob(os.path.join(wheels_dir, "torch-2.14.1+cu126-*.whl"))
    assert torch_wheel, "torch cu126 wheel not found in " + wheels_dir
    for victim in ("torch", "torchgen", "functorch"):
        p = os.path.join(sp_dir, victim)
        if os.path.isdir(p):
            shutil.rmtree(p)
    for victim in glob.glob(os.path.join(sp_dir, "torch-2.14.1+cpu.dist-info")):
        shutil.rmtree(victim)
    print("[swap] torch cpu -> cu126", flush=True)
    with zipfile.ZipFile(torch_wheel[0]) as zf:
        zf.extractall(sp_dir)
    for whl in sorted(glob.glob(os.path.join(wheels_dir, "nv", "*.whl"))):
        with zipfile.ZipFile(whl) as zf:
            zf.extractall(sp_dir)
        print("[ok ]", os.path.basename(whl), flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
