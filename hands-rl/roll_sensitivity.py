"""Separate pregrasp path and compiled model effects on a legacy failure."""

import mujoco as mj
import numpy as np

import bare
from roll_diag import OUT, play, save


def run():
    ref = np.load(OUT / "reference.npz")
    e = bare.Engine()
    pre, shifts = e.pre, e.shifts
    stats = {}
    for mode in ("stock", "shared_pre", "binary", "both"):
        if mode == "binary":
            e.m = mj.MjModel.from_binary_path(str(OUT / "reference.mjb"))
            e.d = mj.MjData(e.m)
        e.pre, e.shifts = (
            (ref["pre"], ref["shifts"])
            if mode in ("shared_pre", "both")
            else (pre, shifts)
        )
        stats[mode] = play(e, 190000)
    stats["pre_delta"] = float(np.max(np.abs(pre - ref["pre"])))
    stats["shifts_delta"] = float(np.max(np.abs(shifts - ref["shifts"])))
    stats["perturb"] = []
    for delta in (-1.0e-13, -1.0e-14, 0.0, 1.0e-14, 1.0e-13):
        e.pre = ref["pre"].copy()
        e.pre[0, 0] += delta
        stats["perturb"].append(dict(delta=delta, **play(e, 190000)))
    linux = e.m
    e.pre, e.shifts = pre, shifts
    native = bare.plant()[0]
    groups = {
        "graph": ["mesh_graph", "mesh_extrema"],
        "polygon": [k for k in dir(native) if k.startswith("mesh_poly")],
        "bvh": ["bvh_aabb", "bvh_nodeid"],
    }
    assert np.array_equal(linux.mesh_vert, native.mesh_vert)
    assert np.array_equal(linux.mesh_graphadr, native.mesh_graphadr)
    stats["mesh"] = {}
    for group in ("graph", "polygon", "bvh", "all"):
        import copy

        e.m = copy.copy(native)
        e.d = mj.MjData(e.m)
        for key, fields in groups.items():
            if group in (key, "all"):
                for field in fields:
                    getattr(e.m, field)[:] = getattr(linux, field)
        stats["mesh"][group] = play(e, 190000)
    save("windows_sensitivity", stats)


if __name__ == "__main__":
    run()
