"""Paired counterfactual grip decisions on the ORCA v2 collision model."""
import argparse
import csv
from pathlib import Path
import mujoco as mj
import numpy as np
from orca_project.contact_eval import command, make, reset

LEVELS = (.55, .95, 1.35)
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
SPLITS = {"train": range(3100, 3140), "validation": range(5100, 5110),
          "test": range(7100, 7124)}
COMMANDS = ("轻握并限制指尖压力", "牢固夹持以抵抗扰动")


def loads(model, data):
    normal = np.zeros(5)
    shear = np.zeros(5)
    piece = model.geom("piece").id
    tips = {model.body("right_" + digit + "_dp").id: i for i, digit in enumerate(DIGITS)}
    force = np.empty(6)
    for j, contact in enumerate(data.contact):
        if piece not in contact.geom:
            continue
        other = contact.geom[1] if contact.geom[0] == piece else contact.geom[0]
        finger = tips.get(model.geom_bodyid[other])
        if finger is not None:
            mj.mj_contactForce(model, data, j, force)
            normal[finger] += max(0, force[0])
            shear[finger] += np.linalg.norm(force[1:3])
    return normal, shear


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--out", type=Path, default=Path("results/tactile"))
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    m = make(args.scene)
    piece = m.geom("piece").id
    m.geom_rgba[piece] = [.95, .04, .08, 1]
    cam = mj.MjvCamera()
    cam.lookat[:] = [.08, .06, .24]
    cam.distance, cam.elevation, cam.azimuth = .32, -22, 65
    images, states, tactile, keys = [], [], [], []
    with mj.Renderer(m, 48, 64) as renderer, (out/"physics.csv").open("w", newline="") as f:
        writer = None
        for split, seeds in SPLITS.items():
            for seed in seeds:
                rng = np.random.default_rng(seed)
                preload = rng.uniform(.52, 1.08)
                pulse = rng.choice([0., 1., 3., 6.])
                m.geom_friction[piece, 0] = rng.uniform(.55, 1.3)
                d = reset(m, seed)
                base = d.mocap_pos[0, 2]
                initial = d.body("test_piece").xpos.copy()
                history = []
                for j in range(400):
                    command(m, d, preload * min(1, j/180))
                    mj.mj_step(m, d)
                    if j in (359, 379, 399):
                        history.append(np.concatenate(loads(m, d)))
                renderer.update_scene(d, camera=cam)
                images.append(renderer.render().copy())
                states.append(d.qpos[:17].copy())
                tactile.append(history)
                keys.append(seed)
                kind = mj.mjtState.mjSTATE_INTEGRATION
                state = np.empty(mj.mj_stateSize(m, kind))
                mj.mj_getState(m, d, state, kind)
                for action, level in enumerate(LEVELS):
                    sim = mj.MjData(m)
                    mj.mj_setState(m, sim, state, kind)
                    mj.mj_forward(m, sim)
                    command(m, sim, level)
                    worst = peak = 0.
                    samples = multi = 0
                    dropped = False
                    for k in range(160):
                        t = k * .02
                        sim.mocap_pos[0, 2] = base - min(.20, max(0., t-.1)*1.)
                        sim.xfrc_applied[m.body("test_piece").id, 0] = pulse if .8 <= t < .92 else 0.
                        mj.mj_step(m, sim, nstep=10)
                        if not np.isfinite(sim.qpos).all() or abs(sim.time-(.82+t)) > 1e-7:
                            raise RuntimeError((seed, action, sim.time))
                        force, _ = loads(m, sim)
                        peak = max(peak, max(force))
                        if t >= .2:
                            samples += 1
                            multi += np.count_nonzero(force > .02) >= 2
                            worst = max(worst, np.linalg.norm(sim.body("test_piece").xpos - initial))
                            if worst > .10:
                                dropped = True
                                break
                    row = dict(split=split, seed=seed, action=action, level_rad=level,
                               preload_rad=preload, pulse_N=pulse, friction=m.geom_friction[piece,0],
                               peak_tip_N=peak, max_drift_mm=worst*1000, multi_fraction=multi/max(samples,1),
                               dropped=int(dropped), observed_s=(k+1)*.02)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
    np.savez_compressed(out/"observations.npz", seeds=keys, rgb=images, qpos=states, contact_N=tactile)

if __name__ == "__main__":
    main()
