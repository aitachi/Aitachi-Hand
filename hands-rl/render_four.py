"""Synchronized solid-hand and cutaway views from the same MuJoCo rollout."""

from four import ROOT, make, run
import json
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont


def render(contact=False):
    if contact:
        import torch
        from train_contact import OUT, build, policy, rollout

        torch.set_num_threads(1)

        def rank(path):
            train = json.loads(path.read_text())
            h = train["history"][train["stage"] - 1]
            return h["dev"], h["progress"]

        chosen = max(sorted(OUT.glob("*.train")), key=rank)
        method, seed = chosen.stem.split("_")
        rows = json.loads(chosen.with_suffix(".eval").read_text())
        selected = next(r for r in rows if r["ok"])
        task = build(record=True)
        act = policy(method, int(seed))
        e = task.e
    else:
        rows = json.loads((ROOT / "four_eval.json").read_text())
        selected = next(
            r for r in rows if r["success"] and r["steps"] <= 150 and not r["air"]
        )
        x = np.array(json.loads((ROOT / "four_policy.json").read_text()))
        e = make()
    c = e.core
    cam = mujoco.MjvCamera()
    colors = ["#FFB955", "#52E8D8", "#9CADFF", "#FD849E"]
    frames = []
    log = []

    def font(n):
        return ImageFont.truetype("DejaVuSans.ttf", n)

    with mujoco.Renderer(c.model, height=344, width=420) as renderer:

        def frame(env, active, tau, da, push):
            t = e.step_count
            deg = -np.degrees(e.spin_acc)
            log.append(
                dict(
                    frame=t,
                    deg=deg,
                    delta=float(da),
                    contact=active.tolist(),
                    torque_Nm=tau.tolist(),
                    push=push.tolist(),
                    stable=e.still,
                )
            )
            panel = Image.new("RGB", (856, 488), "#102339")
            pen = ImageDraw.Draw(panel)
            for j, (dist, az, el) in enumerate([(0.237, 110, -54), (0.086, 90, -88)]):
                cam.lookat[:] = c.palm_position() + np.array(
                    [0.001, -0.009, 0.030 if not j else 0.019]
                )
                cam.distance = dist
                cam.azimuth = az
                cam.elevation = el
                renderer.update_scene(c.data, camera=cam)
                for g in renderer.scene.geoms:
                    if g.objtype != mujoco.mjtObj.mjOBJ_GEOM:
                        continue
                    if j and g.objid != e.coin and g.objid not in e.palm:
                        g.rgba[3] = 0
                    elif not j and g.objid in e.ids:
                        rgb = colors[e.ids.index(g.objid)]
                        g.rgba[:3] = np.array(list(bytes.fromhex(rgb[1:]))) / 255
                panel.paste(Image.fromarray(renderer.render()), (5 + 426 * j, 41))
            pen.text(
                (12, 9),
                f"{method.upper()}  /  FOUR FINGERS  /  1.20"
                if contact
                else "FOUR FINGERS   /   FRICTION 1.20",
                font=font(18),
                fill="white",
            )
            pen.text(
                (442, 9), "CUTAWAY   /   FINGERS HIDDEN", font=font(17), fill="#8CDED3"
            )
            for j, name in enumerate(["INDEX", "MIDDLE", "RING", "LITTLE"]):
                left = j * 212 + 9
                color = colors[j]
                on = active[j] and tau[j] > 1e-6 and da > 1e-4
                pen.rounded_rectangle(
                    (left, 396, left + 199, 431),
                    5,
                    fill=color if on else "#203750",
                    outline=color,
                )
                pen.text(
                    (left + 12, 402),
                    f"{name}    {push[j]:02d}",
                    font=font(18),
                    fill="#102339" if on else color,
                )
            pen.text(
                (10, 450),
                f"{t * 0.02:.2f} s    {deg:.1f}° / 360°",
                font=font(20),
                fill="white",
            )
            pen.text(
                (315, 452),
                f"PALM MIN   {task.low * 1000:.2f} mN"
                if contact
                else "CLOCKWISE PUSH FRAMES",
                font=font(16),
                fill="#AEC4D8",
            )
            pen.text(
                (724, 449),
                "STABLE"
                if e.still >= 5
                else "BRAKE"
                if e.brake_at is not None
                else "ROLL",
                font=font(21),
                fill="#FFD074",
            )
            frames.append(panel)

        if contact:
            task.callback = frame
            r = rollout(task, selected["seed"], act)
        else:
            r = run(e, x, selected["seed"], 300, frame)
    assert r == selected
    if contact:
        (OUT / "demo.json").write_text(
            json.dumps(
                dict(policy=chosen.stem, result=r, loads=task.loads, frames=task.logs)
            )
        )
    else:
        (ROOT / "four_trace.json").write_text(json.dumps(log, indent=1))
    frames[0].save(
        ROOT.parents[1]
        / ("gifs/coin_contact.gif" if contact else "gifs/coin_four.gif"),
        save_all=True,
        append_images=frames[1:],
        duration=[40] * (len(frames) - 1) + [1200],
        loop=0,
    )
    print(r)


if __name__ == "__main__":
    import sys

    render("--final" in sys.argv)
