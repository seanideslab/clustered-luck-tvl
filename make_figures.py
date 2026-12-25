"""Draw the four figures of the paper from results/*.json into figures/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
NAVY, ORANGE, GREY = "#1B4F8A", "#D9660A", "#6B6B6B"
T95 = {8: 2.365, 10: 2.262}  # t(0.975, n - 1) for n populations

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight"})


def load(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def summary(rows, key, value):
    """Sorted keys, with the mean and standard error of value(row) at each key."""
    keys = sorted({r[key] for r in rows})
    groups = [np.array([value(r) for r in rows if r[key] == k]) for k in keys]
    return keys, np.array([g.mean() for g in groups]), \
        np.array([g.std(ddof=1) / len(g) ** 0.5 for g in groups]), len(groups[0])


def fixed_ticks(axis, ticks, labels):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter(labels))
    axis.set_minor_locator(NullLocator())


def step_axis(ax):
    ax.set_xscale("log")
    fixed_ticks(ax.xaxis, [0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.set(xlim=(0.44, 9), xlabel="Step length of events (patches)")


def letter(ax, text, dx):
    ax.text(dx, 1.02, text, transform=ax.transAxes, fontsize=13, fontweight="bold")


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / name)
    plt.close(fig)


def figure1():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.9), sharey=True, layout="constrained")
    titles = ("Wandering luck: streaks", "Scattered luck: single hits")
    for ax, row, title, name in zip(axes, load("streaks"), titles, "ab"):
        signs = np.array(row["signs"])
        for sign, color, marker, label in ((1, NAVY, "o", "gain"), (-1, ORANGE, "x", "loss")):
            person, step = np.nonzero(signs == sign)
            ax.scatter(step + 1, person + 1, s=16, c=color, marker=marker,
                       lw=1.4 if marker == "x" else 0, label=label)
        ax.set(xlim=(-2, 83), ylim=(-1, 42), xlabel="Career step", title=title,
               xticks=[1, 20, 40, 60, 80])
        letter(ax, name, -0.1)
    axes[0].set_ylabel("Person")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "fig1_clustered_luck.png")


def figure2():
    rows = load("lifetimes")
    wandering = [r for r in rows if not r["scattered"]]
    scattered = np.mean([r["k_simulated"] for r in rows if r["scattered"]])
    steps, law, _, _ = summary(wandering, "step", lambda r: r["k_law"])
    _, simulated, _, _ = summary(wandering, "step", lambda r: r["k_simulated"])
    fig, ax = plt.subplots(figsize=(6, 4.1))
    ax.plot(steps, law, color=NAVY, lw=2, label="closed-form law")
    ax.plot(steps, simulated, "o", ms=8, color=NAVY, mfc="white", mew=2, label="simulation")
    ax.axhline(scattered, color=GREY, ls="--", lw=1.5, label="scattered luck")
    step_axis(ax)
    ax.set_yscale("log")
    fixed_ticks(ax.yaxis, [100, 200, 500, 1000, 2000], ["100", "200", "500", "1,000", "2,000"])
    ax.set(ylim=(85, 2300), ylabel="Lifetimes until talent\nexplains half of success")
    ax.annotate("original model", (2, simulated[steps.index(2.0)]), (2.5, 430), fontsize=11,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.legend(loc="upper right")
    save(fig, "fig2_lifetimes.png")


def figure3():
    rows = load("advantage")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.axhline(0, color="black", lw=1)
    for world, color, marker, label in (("TvL-W", ORANGE, "s", "TvL-W"),
                                        ("symmetric", NAVY, "o", "symmetric luck")):
        steps, mean, sem, n = summary([r for r in rows if r["world"] == world], "step",
                                      lambda r: r["luck"] - r["talent"])
        ax.errorbar(steps, mean, yerr=T95[n] * sem, color=color, marker=marker, ms=7, lw=2,
                    capsize=3, label=label)
    step_axis(ax)
    ax.set(ylim=(-0.2, 0.6),
           ylabel="Advantage of reading luck\n(doublings of typical capital)")
    ax.text(0.47, 0.04, "reading luck wins", color=GREY, fontsize=11)
    ax.text(0.47, -0.07, "knowing talent wins", color=GREY, fontsize=11)
    ax.legend(loc="upper right")
    save(fig, "fig3_lucky_beats_talented.png")


def figure4():
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.8), layout="constrained")
    rows, levels = load("exposure"), ["avoid", "passive", "seek"]
    left.plot(levels, [np.mean([r[v]["mean_capital"] for r in rows]) for v in levels], "s-",
              color=ORANGE, lw=2, ms=8, label="average")
    left.plot(levels, [2 ** np.mean([r[v]["mean_log2"] for r in rows]) for v in levels], "o-",
              color=NAVY, lw=2, ms=8, label="typical")
    left.axhline(1, color=GREY, ls="--", lw=1.2)
    left.set_yscale("log")
    fixed_ticks(left.yaxis, [0.1, 1, 100, 1e4, 1e6], ["0.1", "1", "100", "10k", "1M"])
    left.set(xlim=(-0.3, 2.3), ylim=(0.05, 3e7), xlabel="Exposure to events",
             ylabel="Final capital / starting capital")
    left.legend(loc="upper left")
    shares, mean, sem, n = summary(load("insight"), "share_good", lambda r: r["effect_per_sd"])
    right.axhline(0, color="black", lw=1)
    right.errorbar(shares, mean, yerr=T95[n] * sem, color=NAVY, marker="o", ms=7, lw=2, capsize=3)
    right.axvline(0.77, color=ORANGE, ls="--", lw=1.8)
    right.text(0.757, -0.17, "predicted\nbreak-even", color="#B35208", fontsize=11, ha="right")
    right.set(xlim=(0.47, 0.93), ylim=(-0.27, 0.56), xlabel="Share of good events",
              ylabel="Effect of insight\n(doublings per SD)")
    letter(left, "a", -0.22)
    letter(right, "b", -0.22)
    save(fig, "fig4_reversals.png")


if __name__ == "__main__":
    for draw in (figure1, figure2, figure3, figure4):
        draw()
