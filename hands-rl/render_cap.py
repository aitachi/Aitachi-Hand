"""Two simultaneous views with the measured lid attitude and per-finger forces."""

from cap_train import actor
from cap import *
import sys

SCREW = "--screw" in sys.argv
if SCREW:
    from screw import Screw, DIR
elif FLAT and os.getenv("CAP_TUNE", "1") == "1":
    DIR = DIR / "tuned"
from PIL import Image, ImageDraw, ImageFont


def render(preview=False):
    t = (Screw if SCREW else Cap)(2, trace=True)
    p = t.p
    m = p.m
    m.vis.quality.shadowsize = 1024
    m.vis.map.znear = 0.002
    cam = mj.MjvCamera()
    frames = []

    def font(n):
        return ImageFont.truetype("DejaVuSans.ttf", n)

    with mj.Renderer(m, height=348, width=444) as renderer:

        def draw(task):
            if preview and t.i not in (100, 600, 1000, 1500):
                return
            if t.i % 20 and t.i != 1500:
                return
            img = Image.new("RGB", (904, 496), "#102235")
            pen = ImageDraw.Draw(img)
            d = p.d
            for j in (0, 1):
                cam.lookat[:] = (
                    d.xpos[p.obj] if j else [0, 0, 0.194 if SCREW else 0.275]
                )
                cam.distance = 0.112 if j else (0.42 if SCREW else 0.55)
                cam.azimuth = 130 if j else 135
                cam.elevation = (
                    -32
                    if SCREW and j
                    else (-12 - 58 * ramp((t.i - 600) / 190))
                    if j
                    else -16
                )
                renderer.update_scene(d, camera=cam)
                if j and SCREW:
                    for g in renderer.scene.geoms:
                        if g.objtype == mj.mjtObj.mjOBJ_GEOM and m.geom_bodyid[
                            g.objid
                        ] not in (0, p.obj):
                            g.rgba[3] = 0.0
                img.paste(Image.fromarray(renderer.render()), (5 + 450 * j, 44))

            def label(x, y, s, n=17, color="#F1F8FF"):
                pen.text((x, y), s, font=font(n), fill=color)

            label(
                14,
                10,
                "ORCA   /   M10 THUMB SCREW" if SCREW else "ORCA   /   TRIPOD + WRIST",
                19,
            )
            label(
                465,
                11,
                "CUTAWAY   /   HAND HIDDEN" if SCREW else "CAP   /   FOLLOW CAMERA",
                18,
                "#71DACF",
            )
            row = t.trace_rows[-1]
            phase = (
                "APPROACH"
                if t.i < 75
                else "PINCH"
                if t.i < 190
                else "LIFT"
                if t.i < 410
                else "FLIP"
                if t.i < 765
                else "SPIN"
                if t.stable < 50
                else "HOLD"
            )
            if SCREW:
                phase = "PINCH" if t.i < 225 else "DRIVE" if t.stable < 50 else "HOLD"
            label(15, 405, f"{t.i * 0.002:.2f} s   {phase}", 19, "#FFBE5C")
            label(
                226,
                406,
                f"DEPTH {row['depth_mm']:.2f} mm"
                if SCREW
                else f"LIFT {max(0, row['height_mm']):.0f} mm",
            )
            label(
                462,
                406,
                "PITCH 1.5 mm"
                if SCREW
                else f"FLIP {np.degrees(np.arccos(np.clip(row['normal_z'], -1, 1))):.1f}°",
            )
            label(680, 406, f"SPIN {row['spin_deg']:.1f}°")
            for j, name in enumerate(["THUMB", "INDEX", "MIDDLE"]):
                x = 15 + 296 * j
                f = row["forces"][j]
                label(x, 449, f"{name}   {f:.2f} N", 16)
                pen.rectangle((x, 477, x + 260, 483), fill="#28465F")
                if f > 0:
                    pen.rectangle((x, 477, x + min(260, 110 * f), 483), fill="#58CFB8")
            frames.append(img)

        t.render_cb = draw
        rows = json.loads((DIR / "ppo_22_2.eval").read_text())
        selected = next(row for row in rows if row["ok"])
        seed = selected["seed"]
        result = episode(t, seed, actor("ppo", 22))
        print(result)
        if preview:
            for j, img in enumerate(frames):
                img.save(f"cap{j}.png")
            return
        assert result["ok"] and result == selected
        (DIR / "demo.json").write_text(
            json.dumps(dict(result=result, frames=t.trace_rows))
        )
        frames[0].save(
            HERE.parent
            / "gifs"
            / (
                "thumb_screw.gif"
                if SCREW
                else "cap_tuned.gif"
                if DIR.name == "tuned"
                else "cap_flip.gif"
                if FLAT
                else "cap_post.gif"
            ),
            save_all=True,
            append_images=frames[1:],
            duration=[80] * (len(frames) - 1) + [1200],
            loop=0,
        )


if __name__ == "__main__":
    import sys

    render("--preview" in sys.argv)
