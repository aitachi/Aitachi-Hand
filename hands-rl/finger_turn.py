"""Fixed ORCA hand. Only finger actuators are present."""

import json
import re

import mujoco as mj
import numpy as np

from cap import CLOSE, DIGITS, HERE, Q, scene


def fixed_xml(free=True):
    folder = HERE / "assets/orca_v2"
    xml = scene(True)
    xml = re.sub(
        r'<body name="stage".*?<body name="down"',
        '<body name="stage" pos="0 0 .18"><body name="down"',
        xml,
        flags=re.DOTALL,
    )
    xml = re.sub(r"<actuator>.*?</actuator>", "", xml, flags=re.DOTALL)
    for file in ("orcahand_right.mjcf", "orcahand_right_body.xml"):
        path = "models/mjcf/" + file
        raw = (folder / path).read_text()
        inner = raw[raw.index(">", raw.index("<mujoco")) + 1 : raw.rindex("</mujoco>")]
        xml = xml.replace(f'<include file="{path}"/>', inner)
    xml = re.sub('<(joint|position) name="right_wrist[^>]*/>', "", xml)
    if not free:
        xml = xml.replace(
            '<freejoint name="free_lid"/>',
            '<joint name="passive" axis="0 0 1" limited="false" damping=".00016" armature=".000001" frictionloss=".009" margin="0"/>',
        )
        xml = xml.replace(".024 .087", ".012 .087").replace('.087"', '.086"')
    xml = xml.replace('file="models/', 'file="' + folder.as_posix() + "/models/")
    return xml


def build(free=False):
    m = mj.MjModel.from_xml_string(fixed_xml(free))
    m.opt.timestep = 0.002
    m.opt.impratio = 30
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    assert m.nu == 16 and m.njnt == 17
    tips = [
        next(
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body(n).id and m.geom_contype[i]
        )
        for n in DIGITS
    ]
    lid = m.body("lid").id
    for i in tips + list(np.flatnonzero(m.geom_bodyid == lid)) + [m.geom("stand").id]:
        m.geom_condim[i] = 4
        m.geom_margin[i] = 0
        m.geom_friction[i] = [1.2, 0.0002, 0.00001]
        m.geom_solref[i] = [0.005, 1]
        m.geom_solimp[i] = [0.93, 0.99, 0.001, 0.5, 2]
    m.actuator_gainprm[:, 0] = 12
    m.actuator_biasprm[:, 1:3] = [-12, -0.5]
    act = np.argsort(m.actuator_trnid[:, 0])
    assert np.array_equal(m.actuator_trnid[act, 0], np.arange(16))
    assert m.body("right_R-Carpals_8d1f1041").weldid[0] == 0
    return m, tips, act


def plan(m, tips, theta, spread=0, z=0):
    d = mj.MjData(m)
    d.qpos[:10] = Q
    mj.mj_forward(m, d)
    points = np.array(
        [[0, -0.014, 0.1802], [-0.00845, 0.01115, 0.1861], [0.0079, 0.01154, 0.1861]]
    )
    r = np.broadcast_to(theta, (3,))
    xy = points[:, :2]
    dst = points.copy()
    dst[:, :2] = (
        xy * np.cos(r[:, None]) + xy[:, ::-1] * [-1, 1] * np.sin(r[:, None])
    ) * (1 + np.broadcast_to(spread, (3,))[:, None] / 0.014)
    dst[:, 2] += z
    bodies = m.geom_bodyid[tips]
    anchors = np.array(
        [d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b]) for p, b in zip(points, bodies)]
    )
    J = np.zeros((9, m.nv))
    for _ in range(6):
        mj.mj_forward(m, d)
        pos = (
            d.xpos[bodies]
            + (d.xmat[bodies].reshape(-1, 3, 3) @ anchors[:, :, None])[:, :, 0]
        )
        for i, b in enumerate(bodies):
            mj.mj_jac(m, d, J[3 * i : 3 * i + 3], None, pos[i], b)
        j = J[:, :10]
        d.qpos[:10] += j.T @ np.linalg.solve(
            j @ j.T + 0.000003 * np.eye(9), (dst - pos).ravel()
        )
    return d.qpos[:10].copy()


def sense(m, d, tips, *, include_twist=True):
    """Contact force moments plus the torsional friction couple in world Z."""
    f = np.zeros(6)
    loads = np.zeros(3)
    tau = np.zeros(3)
    other = 0
    support = 0
    lid = m.body("lid").id
    for k, c in enumerate(d.contact):
        a, b = c.geom
        if m.geom_bodyid[a] == lid:
            g, sign = b, -1
        elif m.geom_bodyid[b] == lid:
            g, sign = a, 1
        else:
            continue
        mj.mj_contactForce(m, d, k, f)
        if g == m.geom("stand").id:
            support += f[0]
            continue
        if g not in tips:
            other += f[0]
            continue
        i = tips.index(g)
        loads[i] += f[0]
        force = sign * (f[:3] @ c.frame.reshape(3, 3))
        x, y, _ = c.pos - d.xipos[lid]
        tau[i] += (
            x * force[1]
            - y * force[0]
            + (sign * f[3] * c.frame[2] if include_twist else 0)
        )
    return loads, tau, other, support


def cycle(
    m,
    tips,
    lo=-0.16,
    hi=0.34,
    press=(-0.00020186, 0.00047509, 0.00040061),
    gain=(1, 1.13978, 1.05281),
    offset=(0, 0.02886, -0.02396),
):
    def close(v):
        return plan(
            m, tips, (v - lo) * np.array(gain) + lo + offset, -np.asarray(press)
        )

    def away(v):
        return plan(m, tips, (v - lo) * np.array(gain) + lo + offset, 0.002)

    return [
        (0, away(lo)),
        (35, close(lo)),
        (85, close((lo + hi) / 2)),
        (135, close(hi)),
        (165, away(hi)),
        (195, away((lo + hi) / 2)),
        (225, away(lo)),
    ]


def track(nodes):
    return np.column_stack(
        [
            np.interp(np.arange(nodes[-1][0]), [k for k, q in nodes], x)
            for x in np.array([q for k, q in nodes]).T
        ]
    )


def probe_strokes(m, t, a, path, n=3):
    """CEM proxy using force moments only. Final scoring includes torsional friction."""
    d = mj.MjData(m)
    d.qpos[:10] = path[0]
    mj.mj_forward(m, d)
    rows = []
    for i, q in enumerate(np.tile(path, (n, 1))):
        d.ctrl[a[:10]] = q + d.qfrc_bias[:10] / 12
        mj.mj_step(m, d)
        l, u, o, _ = sense(m, d, t, include_twist=False)
        rows.append([d.qpos[16], d.qvel[16], *l, *u, o])
    return np.array(rows)


def floating(m, t, lo=-0.24, hi=0.59, height=0.007, pressure=0.012):
    def grip(v, z):
        return plan(m, t, v, 0, z) + CLOSE * pressure

    def open_(v):
        return plan(m, t, v, 0) - CLOSE * 0.055

    nodes = [
        (0, open_(lo)),
        (65, grip(lo, 0)),
        (100, grip(lo, 0)),
        (160, grip(lo, height / 2)),
        (220, grip(lo, height)),
        (300, grip((lo + hi) / 2, height)),
        (380, grip(hi, height)),
        (440, grip(hi, height / 2)),
        (500, grip(hi, 0)),
        (540, grip(hi, 0)),
        (610, open_(hi)),
        (675, open_((lo + hi) / 2)),
        (740, open_(lo)),
    ]
    return track(nodes)[::2]


OUT = HERE / "finger_turn"


def run(plant, free, program, xy=(0, 0), yaw=0, frozen=False):
    m, t, a = plant
    d = mj.MjData(m)
    d.qpos[:10] = program[0]
    if free:
        d.qpos[16:18] = xy
        d.qpos[19:23] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    else:
        d.qpos[16] = yaw
    mj.mj_forward(m, d)
    history = []
    for q in np.tile(program, (8 if free else 15, 1)):
        d.ctrl[a[:10]] = (program[0] if frozen else q) + d.qfrc_bias[:10] / 12
        mj.mj_step(m, d)
        loads, tau, other, support = sense(m, d, t)
        history.append([*d.qpos, *loads, *tau, other, support])
    raw = np.array(history)
    obs = {
        "q": raw[:, : m.nq],
        "loads": raw[:, -8:-5],
        "torque": raw[:, -5:-2],
        "other": raw[:, -2],
        "support": raw[:, -1],
        "initial": yaw,
    }
    return obs


def score(obs, free):
    q = obs["q"]
    if free:
        w, x, y, z = q[:, 19:23].T
        theta = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        height = q[:, 18] - 0.180
        upright = 1 - 2 * (x * x + y * y)
    else:
        theta = q[:, 16]
        height = np.zeros(len(q))
        upright = np.ones(len(q))
    angle = np.degrees(theta - float(obs["initial"]))
    delta = np.diff(theta, prepend=obs["initial"])
    loaded = obs["loads"] > 0.05
    active = (height > 0.003) if free else loaded.any(axis=1)
    moving = active & (delta > 0) & (obs["support"] < 1e-6)
    work = obs["torque"] * delta[:, None] * 1000
    net = work[active].sum(0)
    positive = np.maximum(work[moving], 0).sum(0)
    turns = np.diff(np.r_[0, angle.reshape(8 if free else 15, -1)[:, -1]])
    useful = np.degrees(delta[active & (obs["support"] < 1e-6)].sum())
    ok = (
        360 <= angle[-1] <= 375
        and np.abs(delta[-50:]).max() < 0.0002
        and obs["other"].max() < 1e-6
        and positive.min() > 0.15
        and turns.min() > 15
        and obs["loads"].max() < 8
    )
    if free:
        ok = (
            ok
            and useful >= 360
            and loaded[active].all()
            and obs["support"][active].max() < 1e-6
            and upright.min() > 0.98
            and obs["support"][-1] > 0.01
            and np.min(height.reshape(8, -1).max(1)) > 0.005
        )
    else:
        ok = ok and net.min() > 0 and obs["support"].max() < 1e-6
    return (
        {
            "ok": bool(ok),
            "angle_deg": float(angle[-1]),
            "loaded_deg": float(useful),
            "turns": turns.tolist(),
            "peak_mm": float(height.max() * 1000),
            "peak_N": obs["loads"].max(0).tolist(),
            "positive_mJ": positive.tolist(),
            "net_mJ": net.tolist(),
            "other_N": float(obs["other"].max()),
        },
        angle,
        height,
    )


def evaluate(free):
    plant = build(free)
    name = "lift" if free else "neck"
    path = floating(*plant[:2]) if free else track(cycle(*plant[:2]))
    assert np.all(path >= plant[0].jnt_range[:10, 0]) and np.all(
        path <= plant[0].jnt_range[:10, 1]
    )
    demo = run(plant, free, path)
    ref = score(demo, free)[0]
    assert ref["ok"]
    np.savez_compressed(OUT / (name + ".npz"), **demo)
    control = score(run(plant, free, path, frozen=True), free)[0]
    assert not control["ok"]
    rng = np.random.default_rng(1712)
    trials = []
    for i in range(100):
        xy = rng.uniform(-0.0005, 0.0005, 2) if free else np.zeros(2)
        yaw = rng.uniform(-np.pi, np.pi)
        result = score(run(plant, free, path, xy, yaw), free)[0]
        trials.append(dict(id=i, xy=xy.tolist(), initial=yaw, **result))
    record = {
        "passed": sum(t["ok"] for t in trials),
        "demo": ref,
        "frozen": control,
        "trials": trials,
    }
    (OUT / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(name, record["passed"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for free in (True, False):
        evaluate(free)
