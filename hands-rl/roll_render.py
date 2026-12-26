"""Render the first held-out sample from the saved joint history. No pose interpolation."""

import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bare import HERE, score
from render_turn import PALETTE, cam, setup
from roll import OUT, plant


def render(tag, preview=False):
    x = np.load(OUT / (tag + ".npz"))["x"]
    launch = score(x)["launch"]
    assert preview or score(x)["ok"]
    m, t, _ = plant()
    setup(m, t)
    m.site("outer").pos[2] = 0.0063
    m.geom("top").pos[2] = 0.00548
    # A contrasting painted stripe on the wall, visual only.
    m.site("inner").pos[:] = [0.014, 0, 0]
    m.site("inner").size[:] = [0.00012, 0.0013, 0.0059]
    d = mj.MjData(m)
    views = [
        cam(152, -20, 0.35, (0, -0.08, 0.214)),
        cam(165, -10, 0.099, (0, 0, 0.185)),
    ]
    indexes = (
        [0, 165, 446, 4059] if preview else list(range(0, len(x), 20)) + [len(x) - 1]
    )
    sm, med, big = [ImageFont.truetype("DejaVuSans.ttf", size) for size in (15, 18, 22)]
    frames = []
    with mj.Renderer(m, height=344, width=444) as r:
        for k in indexes:
            d.qpos[:] = x[k, :23]
            mj.mj_forward(m, d)
            im = Image.new("RGB", (904, 500), "#0a1c2b")
            draw = ImageDraw.Draw(im)
            for j, c in enumerate(views):
                r.update_scene(d, camera=c)
                im.paste(Image.fromarray(r.render()), (5 + 450 * j, 46))
            angle = x[k, 41] - x[299, 41] if k >= 300 else 0
            draw.text((15, 10), "ORCA V2    /    FIXED WRIST", font=med, fill="white")
            draw.text(
                (460, 10),
                tag.split("_")[0].upper() + "    /    ROLL 0.002 m",
                font=med,
                fill="#b2dbea",
            )
            draw.text((773, 7), f"{angle:6.1f}°", font=big, fill="#ffbc57")
            draw.rectangle((454, 39, 899, 42), fill="#31465a")
            draw.rectangle(
                (454, 39, 454 + 445 * np.clip(angle / 360, 0, 1), 42), fill="#ffbc57"
            )
            phase = (
                "GRIP"
                if k < launch
                else "LIFT"
                if k < 300
                else "TURN"
                if k < 3900
                else "BRAKE"
                if k < 3932
                else "HOLD"
            )
            draw.text(
                (15, 400),
                f"{(k + 1) * 0.002:.2f} s     /     {phase}",
                font=med,
                fill="#ffbc57",
            )
            draw.text(
                (315, 400),
                f"RISE   {max(0, x[k, 18] * 1000 - 180):.1f} mm",
                font=med,
                fill="white",
            )
            draw.text(
                (563, 400), f"TABLE LOAD    {x[k, 35]:.3f} N", font=med, fill="#c4e5ed"
            )
            for j, label in enumerate(["THUMB", "INDEX", "MIDDLE"]):
                u = 15 + j * 298
                f = x[k, 29 + j]
                draw.text((u, 445), label, font=sm, fill=PALETTE[j])
                value = "REGRIP" if 300 <= k < 3900 and f < 0.001 else f"{f:.2f} N"
                draw.text((u + 184, 443), value, font=sm, fill="white")
                draw.rounded_rectangle((u, 472, u + 270, 478), 3, fill="#243f52")
                if f > 0.001:
                    draw.rounded_rectangle(
                        (u, 472, u + 270 * min(f / 4.0, 1), 478), 3, fill=PALETTE[j]
                    )
            frames.append(im)
            if preview:
                im.save(OUT / f"preview{k}.png")
    if not preview:
        frames[0].save(
            HERE.parent / "gifs" / ("roll2_" + tag + ".gif"),
            save_all=True,
            append_images=frames[1:],
            duration=[40] * (len(frames) - 1) + [800],
            loop=0,
        )


if __name__ == "__main__":
    render(sys.argv[1], "--preview" in sys.argv)
