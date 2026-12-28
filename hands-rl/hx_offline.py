"""Two actual policy traces. Hold the last frame after early termination."""

import copy

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hx_brake import Arc
from hx_panel import OUT
from render_turn import cam, setup


def replay(v):
    g = Arc()
    g.loss = 0.0
    g.reset(*v["case"])
    e = g.e
    for step, (depth, lead, force, low, extra, z, *action) in enumerate(v["schedule"]):
        e.d = copy.copy(e.d)
        e.angle = np.radians(e.x[e.i - 1, 41])
        e.prev = g.yaw + e.angle
        g.depth, g.lead, g.force, g.low, g.extra, g.z = (
            depth,
            lead,
            force,
            low,
            extra,
            z,
        )
        _, _, done = g.step(np.array(action))
        assert done == (step == 19)
    for k in ("spin", "speed", "min_pairs", "peak", "clear", "slip", "low_mm", "ok"):
        np.testing.assert_allclose(e.result[k], v[k], atol=1e-6)
    return g, dict(case=v["case"], **e.result)


from cg import read, write


def render():
    rows = read(OUT / "brake.json")
    chosen = sorted(
        [r for r in rows if r["spin"] >= 360 and r["clear"]], key=lambda v: -v["spin"]
    )[:2]
    assert len(chosen) == 2
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    frames = [Image.new("RGB", (824, 368), "#0c2033") for _ in range(164)]
    results = []
    for idx, v in enumerate(chosen):
        g, r = replay(v)
        print(r["ok"], r["spin"], r["peak"], flush=True)
        assert not r["ok"]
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
                    "ORCA    /    OFFLINE SEARCH    /    SHARP HEX    /    BOTH FAIL STRICT TEST",
                    font=heading,
                    fill="white",
                )
                color = "#66ead0" if idx == 0 else "#ffa765"
                pen.text(
                    (x + 4, 38),
                    f"Seed {v['case'][2]}    /    support lost   +   overload",
                    font=font,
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
    write(OUT / "offline.json", results)
    frames[0].save(
        OUT / "offline.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        optimize=False,
    )


if __name__ == "__main__":
    render()
