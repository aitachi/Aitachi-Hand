"""Replay the unmodified joint history with two fixed MuJoCo cameras."""

import sys

from PIL import Image, ImageDraw, ImageFont

from finger_turn import HERE, OUT, build, mj, np, score

PALETTE = ["#27d4b0", "#51aafd", "#c495ff"]


def setup(m, t):
    m.vis.quality.shadowsize = 1536
    m.vis.global_.offwidth = 720
    m.vis.global_.offheight = 540
    for tip, color in zip(t, PALETTE):
        for i in np.where(m.geom_bodyid == m.geom_bodyid[tip])[0]:
            if m.geom_matid[i] >= 0 and m.mat_rgba[m.geom_matid[i], 0] > 0.45:
                m.geom_matid[i] = -1
                m.geom_rgba[i, :3] = [
                    int(color[k : k + 2], 16) / 255 for k in (1, 3, 5)
                ]
    m.geom("top").rgba[:3] = [1, 0.56, 0.1]
    m.site("outer").size[:] = [0.006, 0.00155, 0.00012]
    m.site("outer").rgba[:] = [0.06, 0.1, 0.16, 1]
    m.geom("stand").rgba[:3] = [0.17, 0.37, 0.46]
    m.vis.headlight.ambient[:] = 0.38


def cam(az, el, dist, look=(0, 0, 0.185)):
    c = mj.MjvCamera()
    c.azimuth = az
    c.elevation = el
    c.distance = dist
    c.lookat[:] = look
    return c


def render(name):
    free = name == "lift"
    m, t, _a = build(free)
    setup(m, t)
    d = mj.MjData(m)
    obs = np.load(OUT / (name + ".npz"))
    metrics, angle, height = score(obs, free)
    assert metrics["ok"]
    font = lambda size: ImageFont.truetype("DejaVuSans.ttf", size)
    title = font(19)
    small = font(16)
    frames = []
    cameras = [cam(153, -24, 0.37, (0, -0.085, 0.205)), cam(161, -31, 0.106)]
    indexes = list(range(0, len(angle), 20))
    with mj.Renderer(m, height=344, width=444) as r:
        for k in indexes + [len(angle) - 1]:
            d.qpos[:] = obs["q"][k]
            mj.mj_forward(m, d)
            frame = Image.new("RGB", (904, 494), "#0c1e31")
            draw = ImageDraw.Draw(frame)
            for j, c in enumerate(cameras):
                r.update_scene(d, camera=c)
                frame.paste(Image.fromarray(r.render()), (5 + 450 * j, 46))
            draw.text((16, 11), "ORCA   /   FIXED WRIST", font=title, fill="white")
            draw.text(
                (460, 11),
                "LIFT   +   TWIST" if free else "PASSIVE CAP",
                font=title,
                fill="#9ed5e8",
            )
            draw.text((754, 10), f"{angle[k]:6.1f}°", font=font(22), fill="#ffc463")
            draw.rounded_rectangle((455, 39, 897, 42), 2, fill="#31465a")
            draw.rounded_rectangle(
                (455, 39, 455 + 442 * min(max(angle[k] / 360, 0), 1), 42),
                2,
                fill="#ffc463",
            )
            n = 370 if free else 225
            count = 8 if free else 15
            step = k % n
            if free:
                phase = (
                    "PINCH"
                    if step < 53
                    else "LIFT"
                    if step < 110
                    else "TWIST"
                    if step < 205
                    else "LOWER"
                    if step < 274
                    else "RESET"
                )
            else:
                phase = "PINCH" if step < 40 else "TWIST" if step < 145 else "RESET"
            if k == len(angle) - 1:
                phase = "SETTLED"
            draw.text(
                (16, 400),
                f"{(k + 1) * 0.002:.2f} s     /     {phase}",
                font=small,
                fill="#ffc463",
            )
            draw.text(
                (310, 400),
                f"STROKE   {1 + k // n:02d} / {count}",
                font=small,
                fill="white",
            )
            draw.text(
                (503, 400),
                f"LIFT   {max(height[k], 0) * 1000:.1f} mm"
                if free
                else "AXIS   PASSIVE",
                font=small,
                fill="white",
            )
            draw.text((724, 400), "WRIST   0.0°", font=small, fill="white")
            for j, label in enumerate(["THUMB", "INDEX", "MIDDLE"]):
                x = 16 + j * 298
                f = obs["loads"][k, j]
                draw.text((x, 442), label, font=small, fill=PALETTE[j])
                draw.text((x + 189, 442), f"{f:.2f} N", font=small, fill="white")
                draw.rounded_rectangle((x, 469, x + 270, 475), 3, fill="#263e54")
                if f > 0:
                    draw.rounded_rectangle(
                        (x, 469, x + 270 * min(f / 5.5, 1), 475), 3, fill=PALETTE[j]
                    )
            frames.append(frame)
    output = HERE.parent / "gifs" / ("finger_" + name + ".gif")
    output.parent.mkdir(exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=[40] * (len(frames) - 2) + [int((len(angle) - indexes[-1]) * 2), 800],
        loop=0,
    )
    print(output, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["lift", "neck"]:
        render(name)
