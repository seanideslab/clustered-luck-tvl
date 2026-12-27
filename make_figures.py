"""Draw the five figures of the paper from results/*.json into figures/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import scaling

HERE = Path(__file__).resolve().parent
NAVY, ORANGE, GREY = "#1B4F8A", "#D9660A", "#6B6B6B"
T95 = {8: 2.365, 20: 2.093}  # t(0.975, n - 1) for n populations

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
    titles = ("Wandering luck: streaks", "Independent relocation")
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
    steps, simulated, _, _ = summary([r for r in rows if not r["scattered"]], "step",
                                     lambda r: r["k_simulated"])
    theory = [r for r in load("spectral") if r["step"]]
    scattered = next(r for r in load("spectral") if not r["step"])["k_population"]
    fig, ax = plt.subplots(figsize=(6, 4.1))
    ax.plot(steps, [r["k_population"] for r in theory], color=NAVY, lw=2,
            label="theory, talent distribution")
    ax.plot(steps, [r["k_sampled"] for r in theory], color=ORANGE, lw=1.8, ls="--",
            label="theory, simulated populations")
    ax.plot(steps, simulated, "o", ms=8, color=ORANGE, mfc="white", mew=2, label="simulation")
    ax.axhline(scattered, color=GREY, ls=":", lw=1.8, label="independent relocation, theory")
    step_axis(ax)
    ax.annotate("224", (2,224), xytext=(-23,-13),textcoords="offset points",color=NAVY)
    ax.text(.52,108,"103",color=GREY)
    ax.set_yscale("log")
    fixed_ticks(ax.yaxis, [100, 200, 500, 1000, 2000], ["100", "200", "500", "1,000", "2,000"])
    ax.set(ylim=(85, 2300), ylabel="Careers until talent\nexplains half of variance")
    ax.legend(loc="upper right")
    save(fig, "fig2_lifetimes.png")


def figure3():
    rows = load("memory")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.7), sharey=True, layout="constrained")
    panels = (("symmetric", "retreat", "Symmetric luck:\nretreat after loss"),
              ("TvL-W", "retreat", "TvL-W:\nretreat after loss"),
              ("TvL", "advance", "Original model:\nadvance after gain"))
    for ax, (world, rule, title), name in zip(axes, panels, "abc"):
        ax.axhline(0, color="black", lw=1)
        for order, color, marker, line, label in (
                ("true", NAVY, "o", "-", "true order of events"),
                ("shuffled", ORANGE, "s", "--", "shuffled order")):
            steps, mean, sem, n = summary([r for r in rows if r["world"] == world], "step",
                                          lambda r: r[order][rule] - r[order]["trait"])
            ax.errorbar(steps, mean, yerr=T95[n] * sem, color=color, marker=marker, ls=line,
                        ms=6, lw=2, capsize=3, label=label)
        limit=2.5 if world=="TvL" else 4
        ax.axvline(limit,color=GREY,ls=":",lw=1.3)
        ax.text(limit,.48,f" {limit}",fontsize=9,color=GREY)
        step_axis(ax)
        ax.set(xlabel="Step length", title=title, ylim=(-0.2, 0.55))
        letter(ax, name, -0.12)
    axes[0].set_ylabel("Gain over the trait rule\n(doublings)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "fig3_memory.png")


def best_durations(settings, world):
    """Best response duration at each step length, with its jackknife interval."""
    rows = [r for r in load("scaling") if r["settings"] == settings]
    steps = sorted({r["step"] for r in rows})
    best = [scaling.best_duration_interval(
        rows[0]["durations"], [r["gain"][world] for r in rows if r["step"] == s]) for s in steps]
    return np.array(steps), np.array(best).T


def theory_durations(world, n_events, clean=False):
    rows = load("scaling_theory")
    best = [next(c["best"] for c in r["curves"] if c["world"] == world
                 and c["n_events"] == n_events and c["clean"] == clean) for r in rows]
    return np.array([r["step"] for r in rows]), np.array(best)


def duration_points(ax, x, best, color, marker, label, scale=1.0):
    mid, low, high = best * scale
    ax.errorbar(x, mid, yerr=[mid - low, high - mid], color=color, marker=marker, ls="none",
                ms=6.5, mfc="white", mew=1.8, capsize=2, label=label)


def figure4():
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.6), layout="constrained")
    (curves, speed), (collapse, noise) = axes
    shades = ("#0B2A4F", "#1B4F8A", "#4E86C4", "#8DB4DE")

    rows = [r for r in load("scaling") if r["settings"] == "500"]
    theory = {r["step"]: r for r in load("scaling_theory")}
    for step, color, marker in zip((0.5, 1.0, 2.0, 4.0), shades, "osD^"):
        h = np.array(rows[0]["durations"])
        gain = np.mean([r["gain"]["symmetric"] for r in rows if r["step"] == step], 0) / 640
        per_step = np.array(next(c["gain"] for c in theory[step]["curves"]
                                 if c["world"] == "symmetric" and c["n_events"] == 500))
        keep = (h > 0) & (h <= 200)
        curves.plot(h[keep], 100 * (gain - gain[0])[keep], marker, color=color, ms=5.5,
                    mfc="white", mew=1.6, label=f"{step:g}")
        x = np.array(theory[step]["durations"])
        keep = (x > 0) & (x <= 200)
        curves.plot(x[keep], 100 * (per_step - per_step[0])[keep], color=color, lw=1.8)
    curves.axhline(0, color="black", lw=1)
    curves.set_xscale("log")
    fixed_ticks(curves.xaxis, [1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    curves.set(ylim=(-0.45, 3.3), xlabel="Response duration h (steps)", title="A best duration exists",
               ylabel="Gain over never responding\n(doublings per 100 steps)")
    curves.legend(title="step length d", loc="upper right", ncols=2, columnspacing=1,
                  handletextpad=0.2)

    gain_per_contact = 0.6
    offset = load("scaling_summary")[0]["fit"]["offset"]
    for (n_events, color, marker) in zip((125, 250, 500, 1000), shades, "osD^"):
        steps, best = best_durations(str(n_events), "symmetric")
        used = best[0] > 0
        duration_points(speed, steps[used], best[:, used], color, marker, f"{n_events:,}")
        payback = scaling.payback_time(gain_per_contact, n_events=n_events)
        used = steps <= 4
        size = steps[used] ** 2 / 4
        duration_points(collapse, payback * size, best[:, used] + offset, color, marker, None, size)
        x, y = theory_durations("symmetric", n_events)
        speed.plot(x[y > 0], y[y > 0], color=color, lw=1.8)
        used = x <= 4
        collapse.plot(payback * x[used] ** 2 / 4, (y[used] + offset) * x[used] ** 2 / 4,
                      color=color, lw=1.5)
    for ax in (speed, noise):
        ax.set_xscale("log")
        ax.set_yscale("log")
        fixed_ticks(ax.xaxis, [0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        ax.set(xlim=(0.43, 6.5), xlabel="Step length d (patches)",
               ylabel="Best duration h* (steps)")
    fixed_ticks(speed.yaxis, [1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    speed.set(ylim=(0.4, 130), title="Faster events, shorter memory")
    speed.legend(title="number of events", loc="lower left", ncols=2, columnspacing=1,
                 handletextpad=0.2)

    collapse.set_xscale("log")
    collapse.set_yscale("log")
    fixed_ticks(collapse.xaxis, [1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    fixed_ticks(collapse.yaxis, [1, 10, 100], ["1", "10", "100"])
    collapse.set(xlabel="$t_p\\, d^2/R^2$", ylabel="$(h^* + h_0)\\, d^2/R^2$",
                 title="One curve after rescaling")

    for settings, clean, color, marker, label in (
            ("clean", True, NAVY, "o", "lost encounters only"),
            ("500", False, ORANGE, "s", "retry fees count as losses")):
        steps, best = best_durations(settings, "TvL-W")
        duration_points(noise, steps, best, color, marker, label)
        noise.plot(*theory_durations("TvL-W", 500, clean), color=color, lw=1.8)
    fixed_ticks(noise.yaxis, [1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    noise.set(ylim=(0.9, 60), title="False alarms shorten memory")
    noise.legend(loc="upper right", handletextpad=0.2)
    for ax, name in zip(axes.flat, "abcd"):
        letter(ax, name, -0.2)
    save(fig, "fig4_memory_scaling.png")


def figure5():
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
    save(fig, "fig5_reversals.png")


if __name__ == "__main__":
    for draw in (figure1, figure2, figure3, figure4, figure5):
        draw()
