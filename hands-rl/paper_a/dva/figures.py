import csv, numpy as np, matplotlib.pyplot as plt


def rows(name):
    return list(csv.DictReader(open(name + ".csv")))


plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#153650",
        "axes.labelcolor": "#153650",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
    }
)


def finish(name):
    plt.tight_layout()
    plt.savefig(name + ".png", dpi=165, bbox_inches="tight")
    plt.close()


f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, d in zip(ax, [0, 4]):
    a.axhline(0, color="#5b7383", lw=1)
    for g, c in zip(["high", "all", "low"], ["#b85128", "#167869", "#456ab0"]):
        r = [
            z
            for z in rows("timing_summary")
            if z["delay"] == str(d) and z["group"] == g
        ]
        x, y, l, h = np.array(
            [
                [float(z[k]) for k in ["sigma", "late_minus_early", "lo", "hi"]]
                for z in r
            ]
        ).T
        a.plot(x, y, "o-", label=g, color=c)
        a.fill_between(x, l, h, color=c, alpha=0.14)
    a.set(title=f"Delay {d}", xlabel="Shock scale", xticks=x, ylim=(-0.64, 0.7))
    a.grid(axis="y", alpha=0.16)
ax[0].set_ylabel("Late minus early (points)")
ax[0].legend(frameon=False, ncol=3, loc="upper left")
finish("timing")
r = [z for z in rows("effects") if z["family"] == "protected"]
f, a = plt.subplots(figsize=(9, 3))
for i, z in enumerate(r[::-1]):
    x, l, h = [float(z[k]) * 1000 for k in ["mean", "low", "high"]]
    a.plot([l, h], [i, i], lw=2, color="#4a7293")
    a.scatter(x, i, s=30, color="#087e70")
a.axvline(0, ls="--", color="#bc5629")
a.set(
    yticks=range(8),
    yticklabels=[z["effect"] for z in r[::-1]],
    xlabel="Effect (thousandths of one net point), simultaneous intervals",
)
a.grid(axis="x", alpha=0.18)
finish("interaction")
r = rows("hopper")
f, a = plt.subplots(figsize=(9, 3))
x = np.arange(len(r))
y = np.array([float(z["diff"]) for z in r])
a.bar(x, y, color=np.where(y > 0, "#087e70", "#b85128"))
a.set(
    xticks=x,
    xticklabels=[z["seed"] for z in r],
    ylabel="Weighted minus plain return",
    xlabel="New training seed",
)
a.axhline(0, lw=0.8, color="#455768")
finish("paired")
