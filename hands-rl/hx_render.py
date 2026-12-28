"""Two actual policy traces. Hold the last frame after early termination."""

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cg import read, write
from hx_panel import OUT
from render_turn import cam, setup


def render():
    policy = "trpo_11"
    rows = read(OUT / f"test_{policy}.json")
    chosen = [
        next(v for v in rows if v["case"][-1] == "fillet90" and v["ok"]),
        max((v for v in rows if v["case"][-1] == "hex"), key=lambda v: v["spin"]),
    ]
    from hx_panel import Force, gx

    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    frames = [Image.new("RGB", (824, 368), "#0c2033") for _ in range(164)]
    results = []
    for idx, v in enumerate(chosen):
        g = Force()
        r = g.run(tuple(v["case"]), gx.actor(policy, OUT))
        print(r["ok"], r["spin"], r["peak"], flush=True)
        assert idx or r["ok"]
        assert not idx or not r["ok"]
        results.append(r)
        e = g.e
        m = e.m
        setup(m, e.t)
        m.site("outer").pos[2] = 0.0063
        m.geom("top").rgba[3] = 0
        m.site("inner").size[:] = 0.0001
        d = mj.MjData(m)
        x = 8 + 408 * idx
        with mj.Renderer(m, height=238, width=400) as renderer:
            for k, frame in enumerate(frames):
                n = min(k * 25, e.i - 1)
                row = e.x[n]
                d.qpos[:] = row[:23]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=cam(165, -26, 0.115))
                frame.paste(Image.fromarray(renderer.render()), (x, 67))
                pen = ImageDraw.Draw(frame)
                pen.text(
                    (12, 8),
                    "ORCA    /    TRPO 11      +      FIXED WRIST     /     MuJoCo     /     physics replay",
                    font=heading,
                    fill="white",
                )
                color = "#66ead0" if idx == 0 else "#ffa765"
                pen.text(
                    (x + 4, 38),
                    (
                        "90% fillet    /    PASS"
                        if idx == 0
                        else "Sharp hexagon    /    FAIL"
                    )
                    + f"    {v['case'][0]} mm",
                    font=heading,
                    fill=color,
                )
                spin = row[41] - e.x[299, 41] if n >= 300 else 0
                pen.text(
                    (x + 4, 309),
                    f"{n * 0.002:.2f} s     {spin:6.1f} deg     load {sum(row[29:32] > 0.001)}/3     peak {e.x[: n + 1, 29:32].max():.2f} N",
                    font=font,
                    fill="white",
                )
                pen.rectangle((x + 4, 337, x + 394, 341), fill="#24435e")
                pen.rectangle(
                    (x + 4, 337, x + 4 + 390 * np.clip(spin / 360, 0, 1), 341),
                    fill=color,
                )
                if n == e.i - 1 and idx:
                    pen.text((x + 4, 344), "Episode ended", font=font, fill=color)
    write(OUT / "demo.json", results)
    frames[0].save(
        OUT / "handoff.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        optimize=False,
    )


if __name__ == "__main__":
    render()
