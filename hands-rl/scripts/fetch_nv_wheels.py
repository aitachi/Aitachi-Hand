"""Fetch NVIDIA CUDA runtime wheels from the aliyun PyPI mirror and unpack
them straight into a venv's site-packages (no pip; works around broken
distutils on copied venvs).

Usage: python fetch_nv_wheels.py <site-packages-dir> <download-dir>
"""
import html
import os
import re
import sys
import urllib.request
import zipfile

BASE = "https://mirrors.aliyun.com/pypi/simple/"
PKGS = [
    ("nvidia-cublas-cu12", "12.6.4.1"),
    ("nvidia-cuda-runtime-cu12", "12.6.77"),
    ("nvidia-cuda-nvrtc-cu12", "12.6.85"),
    ("nvidia-cufft-cu12", "11.3.0.4"),
    ("nvidia-curand-cu12", "10.3.7.77"),
    ("nvidia-cusolver-cu12", "11.7.1.2"),
    ("nvidia-cusparse-cu12", "12.5.4.2"),
    ("nvidia-cufile-cu12", "1.11.1.6"),
    ("nvidia-cuda-cupti-cu12", "12.6.80"),
    ("nvidia-nvtx-cu12", "12.6.77"),
    ("nvidia-nvjitlink-cu12", "12.6.85"),
    ("nvidia-cudnn-cu12", "9.10.2.21"),
    ("nvidia-cusparselt-cu12", "0.7.1"),
    ("nvidia-nccl-cu12", "2.29.3"),
    ("nvidia-nvshmem-cu12", "3.4.5"),
]


def pick_link(page: str, pkg: str, ver: str):
    links = re.findall(r'href="([^"]+)"', page)
    stem = f"{pkg.replace('-', '_')}-{ver}"
    def ok(u):
        return (stem in u and "x86_64" in u and "manylinux" in u
                and "aarch64" not in u)
    cands = [u for u in links if ok(u)]
    if not cands:
        cands = [u for u in links if stem in u and "py3-none-any" in u]
    if not cands:
        raise RuntimeError(f"no wheel for {pkg}=={ver}")
    return html.unescape(cands[-1])


def main(sp_dir: str, dl_dir: str):
    os.makedirs(dl_dir, exist_ok=True)
    for pkg, ver in PKGS:
        page = urllib.request.urlopen(BASE + pkg + "/", timeout=60).read().decode()
        url = pick_link(page, pkg, ver)
        if url.startswith("../../"):
            url = BASE.replace("/simple/", "/") + url[6:]
        url = url.split("#")[0]
        fn = os.path.join(dl_dir, url.split("/")[-1])
        if not os.path.isfile(fn):
            print(f"[get] {pkg}=={ver} <- {fn}", flush=True)
            urllib.request.urlretrieve(url, fn)
        with zipfile.ZipFile(fn) as zf:
            zf.extractall(sp_dir)
        print(f"[ok ] {pkg} extracted", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
