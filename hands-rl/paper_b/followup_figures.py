"""Render paired effects without assuming independent branches or tuning panels."""

from figures import plt, np, pd, teal, orange, blue, export


def follow():
    raw = pd.read_csv("persistence/summary.csv", dtype={"contrast": str})
    sel = raw[(raw.rule == "split_return") & (raw.contrast != "16-1")]
    omit = pd.read_csv("persistence/omissions.csv")
    sub = omit[omit.factor == "update"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for ax in axs:
        ax.axhline(0, lw=0.9, color="#657c83")
        ax.grid(axis="y", alpha=0.2)
    ax = axs[0]
    x = np.arange(5)
    ax.plot(x, sel.delta * 1000, marker="o", color=teal)
    ax.fill_between(x, sel.lo * 1000, sel.hi * 1000, color=teal, alpha=0.13)
    ax.set_xticks(x, sel.contrast)
    ax.set_xlabel("Updates since intervention, including first")
    ax.set_ylabel("Change per step  × 1,000")
    ax.set_title("One choice, no reselection", loc="left")
    ax = axs[1]
    data = pd.concat([raw.query("rule=='split_return' and contrast=='16-1'"), sub])
    for i, row in enumerate(data.itertuples()):
        c = blue if i == 0 else orange
        ax.plot([i, i], [row.lo * 1000, row.hi * 1000], lw=2, color=c)
        ax.scatter(i, row.delta * 1000, s=40, color=c)
    ax.set_xticks(range(4), ["All", "Omit 1", "Omit 16", "Omit 64"])
    ax.set_title("Difference at 16 minus 1", loc="left")
    ax.set_xlabel("Intervention times retained")
    ax.set_ylabel("Change per step  × 1,000")
    export("durability")


def choice():
    panels = pd.read_csv("reselection/panels.csv")
    summary = pd.read_csv("reselection/summary.csv").query("excluded=='none'")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3), layout="constrained", sharey=True)
    for ax, case, title in zip(
        axs, ["test", "shift"], ["Original dynamics", "Changed dynamics"]
    ):
        s = summary[summary.stage == case].iloc[0]
        v = panels[panels.stage == case]
        ax.axhline(0, c="#5e7481", lw=1)
        ax.axhline(s.locked_delta * 1000, color=orange, ls="--", label="Original lock")
        ax.axhline(s.delta * 1000, color=blue, label="Mean of 12")
        ax.fill_between(
            [0.5, 12.5], s.joint_lo * 1000, s.joint_hi * 1000, color=blue, alpha=0.09
        )
        ax.scatter(v.panel, v.delta * 1000, c=teal, s=35, zorder=5)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Fresh tuning panel")
        ax.set_title(title, loc="left")
    axs[0].legend(
        frameon=False,
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
    )
    axs[0].set_ylabel("Dynamic minus fixed  × 1,000")
    export("tuning_panels")


def neural():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    m = pd.read_csv("metric/summary.csv", dtype={"level": str})
    for key, c, label in [
        ("score", orange, "Score"),
        ("forecast", teal, "Forecast"),
        ("shrink", blue, "Constrained"),
        ("permuted", "#8676a3", "Rotated"),
    ]:
        d = m[(m.method == key) & (m.group == "update")]
        axs[0].plot(np.arange(4), d.mean_rms, color=c, marker="o", label=label)
    axs[0].set_xticks(range(4), ["2", "16", "64", "128"])
    axs[0].set_xlabel("Training update")
    axs[0].set_ylabel("Weight RMS discrepancy")
    axs[0].set_yscale("log")
    axs[0].legend(frameon=False, ncol=2, fontsize=8)
    axs[0].set_title("Matching the realized metric", loc="left")
    for j, stage in enumerate(["confirm", "repeat", "transfer"]):
        d = (
            pd.read_csv(f"neural/{stage}/summary.csv")
            .query("task=='all'")
            .set_index("contrast")
        )
        for i, (key, c) in enumerate([("aware-fixed", blue), ("shrink-adam", teal)]):
            x = j + (i - 0.5) * 0.15
            s = d.loc[key]
            axs[1].plot([x, x], [1000 * s.lo, 1000 * s.hi], lw=2, color=c)
            axs[1].scatter(
                x,
                1000 * s.delta,
                c=c,
                s=32,
                label=["Aware − fixed", "Constrained − projected"][i]
                if j == 0
                else None,
            )
    axs[1].axhline(0, c="#5e7481", lw=1)
    axs[1].set_xticks(range(3), ["Source (24)", "Repeat (72)", "Wheel (24)"])
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    axs[1].set_ylabel("Reward difference  × 1,000")
    axs[1].set_title("Full training outcomes", loc="left")
    for a in axs:
        a.grid(axis="y", alpha=0.2)
    export("neural_results")


if __name__ == "__main__":
    follow()
    choice()
    neural()
