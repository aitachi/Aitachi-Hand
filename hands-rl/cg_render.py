"""Roll out seed 11 on the first nominal-friction trial of each held-out diameter."""

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bare import HERE, score
from cg_refine import OUT, TEST, Bank, actor, choose
from render_turn import cam, setup


def render():
    pi = actor(OUT / "joint_11.npz")
    bank = Bank()
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    big = ImageFont.truetype("DejaVuSans.ttf", 18)
    frames = [Image.new("RGB", (816, 666), "#091b2c") for _ in range(204)]
    for idx, d in enumerate(TEST):
        p = choose(d, 0)
        sample = 610000 + d * 100
        result = bank.run((d, 0, sample), p, pi, record=OUT / f"panel_{d}.npz")
        e = bank.e
        m, t = e.m, e.t
        print(d, p, result["spin"], result["ok"], flush=True)
        assert score(e.x)["ok"]
        setup(m, t)
        m.site("outer").pos[2] = 0.0063
        m.geom("top").pos[2] = 0.00548
        m.site("inner").pos[:] = [d * 0.0005, 0, 0]
        m.site("inner").size[:] = [0.00012, 0.0013, 0.0059]
        a = mj.MjData(m)
        camera = cam(165, -12, 0.116, (0, 0, 0.185))
        x0 = 8 + 404 * (idx % 2)
        y0 = 48 + 306 * (idx // 2)
        with mj.Renderer(m, height=232, width=396) as r:
            for frame, k in zip(frames, [*range(0, 4060, 20), 4059]):
                row = e.x[k]
                a.qpos[:] = row[:23]
                mj.mj_forward(m, a)
                r.update_scene(a, camera=camera)
                frame.paste(Image.fromarray(r.render()), (x0, y0 + 28))
                pen = ImageDraw.Draw(frame)
                if idx == 0:
                    pen.text(
                        (12, 9),
                        "ORCA    /    HELD-OUT CAPS      +      PPO 11",
                        font=big,
                        fill="white",
                    )
                    pen.text(
                        (580, 9),
                        f"1.20  /  2 mm     {(k + 1) * 0.002:.2f} s",
                        font=big,
                        fill="#ffc568",
                    )
                angle = row[41] - e.x[299, 41] if k >= 300 else 0
                pen.text(
                    (x0 + 4, y0),
                    f"{d} mm    /    pose {p:02d}",
                    font=font,
                    fill="#b5d9ed",
                )
                pen.text((x0 + 292, y0), f"{angle:7.2f}°", font=big, fill="#ffc568")
                pen.rectangle((x0, y0 + 260, x0 + 395, y0 + 263), fill="#26495d")
                pen.rectangle(
                    (x0, y0 + 260, x0 + 395 * np.clip(angle / 360, 0, 1), y0 + 263),
                    fill="#48d7b8",
                )
                phase = (
                    "GRIP"
                    if k < result["launch"]
                    else "LIFT"
                    if k < 300
                    else "TURN"
                    if k < 3900
                    else "HOLD"
                )
                pen.text(
                    (x0 + 4, y0 + 270),
                    f"{phase}   rise {(row[18] - 0.18) * 1000:4.1f} mm   support {int(sum(row[29:32] > 0.001))}/3",
                    font=font,
                    fill="white",
                )
    frames[0].save(
        HERE.parent / "gifs" / "geometry_transfer.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[40] * 203 + [900],
        loop=0,
    )


if __name__ == "__main__":
    render()
