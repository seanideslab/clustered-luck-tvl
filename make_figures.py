"""Draw the seven figures and the graphical abstract of the paper into figures/."""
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
    """Step lengths, and the best durations of the product and the floor closure."""
    rows = load("scaling_theory")
    best = [[next(c["best"] for c in r["curves"] if c["world"] == world
                  and c["n_events"] == n_events and c["clean"] == clean)
             for r in rows if r["closure"] == closure] for closure in ("product", "floor")]
    return np.array([r["step"] for r in rows if r["closure"] == "floor"]), np.array(best)


def band(ax, x, two_curves, color):
    ax.fill_between(x, *two_curves, color=color, alpha=0.3, lw=0)
    for y in two_curves:
        ax.plot(x, y, color=color, lw=0.9)


def duration_points(ax, x, best, color, marker, label, scale=1.0):
    mid, low, high = best * scale
    ax.errorbar(x, mid, yerr=[mid - low, high - mid], color=color, marker=marker, ls="none",
                ms=6.5, mfc="white", mew=1.8, capsize=2, label=label)


def figure4():
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.6), layout="constrained")
    (curves, speed), (collapse, noise) = axes
    shades = ("#0B2A4F", "#1B4F8A", "#4E86C4", "#8DB4DE")

    rows = [r for r in load("scaling") if r["settings"] == "500"]
    theory = {(r["step"], r["closure"]): r for r in load("scaling_theory")}
    for step, color, marker in zip((0.5, 1.0, 2.0, 4.0), shades, "osD^"):
        h = np.array(rows[0]["durations"])
        gain = np.mean([r["gain"]["symmetric"] for r in rows if r["step"] == step], 0) / 640
        keep = (h > 0) & (h <= 200)
        curves.plot(h[keep], 100 * (gain - gain[0])[keep], marker, color=color, ms=5.5,
                    mfc="white", mew=1.6, label=f"{step:g}")
        x = np.array(theory[step, "floor"]["durations"])
        keep = (x > 0) & (x <= 200)
        closures = [np.array(next(c["gain"] for c in theory[step, closure]["curves"]
                                  if c["world"] == "symmetric" and c["n_events"] == 500))
                    for closure in ("product", "floor")]
        band(curves, x[keep], [100 * (g - g[0])[keep] for g in closures], color)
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
        band(speed, x, y, color)
        band(collapse, payback * x ** 2 / 4, (y + offset) * x ** 2 / 4, color)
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
            ("clean", True, NAVY, "o", "only losses > 0.2"),
            ("500", False, ORANGE, "s", "retry fees count as losses")):
        steps, best = best_durations(settings, "TvL-W")
        duration_points(noise, steps, best, color, marker, label)
        band(noise, *theory_durations("TvL-W", 500, clean), color)
    fixed_ticks(noise.yaxis, [1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    noise.set(ylim=(0.9, 60), title="False alarms shorten memory")
    noise.legend(loc="upper right", handletextpad=0.2)
    for ax, name in zip(axes.flat, "abcd"):
        letter(ax, name, -0.2)
    save(fig, "fig4_memory_scaling.png")


def figure5():
    """Two checks of the clocks: a comparison free of any fit, and one clock per talent."""
    checks = load("clock_checks")
    fig, (lattice, people) = plt.subplots(1, 2, figsize=(7.4, 4.3), layout="constrained")
    offset = load("scaling_summary")[0]["fit"]["offset"]
    h = np.geomspace(1.5, 40, 200)
    lattice.plot(h, np.log(4 + 3 * offset / h) / np.log(4), color=NAVY, lw=2,
                 label="two clocks, $h_0 = 2.2$")
    power = checks["plain_power"]
    lattice.axhline(power["alpha"] + power["beta"] / 2, color=ORANGE, ls="--", lw=1.8,
                    label="pure power law")
    lattice.axhline(1, color=GREY, ls=":", lw=1.6)
    lattice.text(1.6, 1.008, "slow limit", color=GREY, fontsize=11)
    for slow, face, label in ((False, "white", "simulation"), (True, NAVY, "slower events, not fitted")):
        rows = [r for r in checks["lattice"] if r["slow"] == slow]
        lattice.errorbar([r["partner"] for r in rows], [r["exponent"] for r in rows],
                         yerr=[r["half_width"] for r in rows], ls="none", marker="o", ms=7.5,
                         color=NAVY, mfc=face, mew=1.8, capsize=2.5, label=label)
    lattice.set_xscale("log")
    fixed_ticks(lattice.xaxis, [2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    lattice.set(xlim=(1.4, 42), ylim=(0.98, 1.6), title="Both clocks four times slower",
                xlabel="Best duration before slowing (steps)",
                ylabel="Local exponent of best duration")
    lattice.legend(loc="upper right", handlelength=1.6, labelspacing=0.35)

    for step, color, marker in ((0.5, "#0B2A4F", "o"), (1.0, ORANGE, "s"), (2.0, "#4E86C4", "^")):
        rows = [r for r in checks["individuals"] if r["step"] == step]
        talent = [r["talent"] for r in rows]
        people.plot(talent, [r["predicted"] for r in rows], color=color, lw=2)
        mid, low, high = np.array([r["best"] for r in rows]).T
        people.errorbar(talent, mid, yerr=[mid - low, high - mid], ls="none", marker=marker, ms=6.5,
                        color=color, mfc="white", mew=1.8, capsize=2.5, label=f"d = {step:g}")
    people.set_yscale("log")
    fixed_ticks(people.yaxis, [1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    people.set(ylim=(1, 62), xlabel="Talent T", ylabel="Best duration h* (steps)",
               title="Each talent has its own clock", xticks=[0.4, 0.5, 0.6, 0.7, 0.8])
    people.legend(loc="lower left")
    letter(lattice, "a", -0.2)
    letter(people, "b", -0.2)
    save(fig, "fig5_clock_checks.png")


def figure6():
    """Who gains from memory in either extension, and whose speed sets its best duration."""
    fig, (symmetric, wiseman, speed) = plt.subplots(1, 3, figsize=(10.6, 4.3), layout="constrained",
                                                    width_ratios=(1, 1, 1.25))
    bands = ("low", "middle", "high")
    for ax, world, title in ((symmetric, "symmetric", "Symmetric model"), (wiseman, "TvL-W", "TvL-W")):
        row = next(r for r in load("information") if r["world"] == world and r["step"] == 2)
        for k, (agent, color, label) in enumerate((
                ("memory", "#8DB4DE", f"same {row['blind_timed'][1]}-step retreat\nfor everyone"),
                ("both", NAVY, "retreat timed\nby own traits"))):
            gain = np.array([[p[b][agent] - p[b]["talent"] for b in bands]
                             for p in row["populations"]])
            ax.bar(np.arange(3) + 0.38 * (k - 0.5), gain.mean(0), 0.36, color=color, label=label,
                   yerr=T95[20] * gain.std(0, ddof=1) / 20 ** 0.5,
                   error_kw=dict(capsize=2.5, lw=1.2))
        ax.set(xticks=range(3), ylim=(0, 1.12), xlabel="Talent T", title=title,
               xticklabels=["< 0.5", "0.5–0.7", "≥ 0.7"])
        ax.legend(loc="upper right", labelspacing=0.4)
    symmetric.set_ylabel("Gain over the trait rule\n(doublings)")

    rows = [r for r in load("two_speeds") if r["n_steps"] == 80]
    h = np.array(rows[0]["durations"])
    for good, bad, color, marker, line in ((0.5, 0.5, NAVY, "o", "-"), (4, 0.5, NAVY, "s", "--"),
                                           (0.5, 4, ORANGE, "o", "-"), (4, 4, ORANGE, "s", "--")):
        gain = np.mean([r["gain"]["symmetric"] for r in rows
                        if r["good"] == good and r["bad"] == bad], 0)
        speed.plot(h[1:], (gain - gain[0])[1:], marker=marker, ls=line, color=color, lw=1.8,
                   ms=5.5, mfc="white", mew=1.5, label=f"{bad:g} / {good:g}")
    speed.axhline(0, color="black", lw=1)
    speed.set_xscale("log")
    fixed_ticks(speed.xaxis, [1, 3, 10, 30, 80], ["1", "3", "10", "30", "80"])
    speed.set(xlabel="Response duration h (steps)", title="Slow setbacks prolong retreat",
              ylabel="Gain over never responding\n(doublings)")
    speed.set_ylim(-0.45, 2.45)
    speed.legend(title="step length: bad / good events", loc="upper left", ncols=2,
                 columnspacing=1)
    for ax, name, dx in ((symmetric, "a", -0.2), (wiseman, "b", -0.12), (speed, "c", -0.16)):
        letter(ax, name, dx)
    save(fig, "fig6_who_gains.png")


def figure7():
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 4), layout="constrained")
    rows, levels = load("exposure"), ["avoid", "passive", "seek"]
    exact = load("reversals")[0]
    left.plot(levels, [np.mean([r[v]["mean_capital"] for r in rows]) for v in levels], "s-",
              color=ORANGE, lw=2, ms=8, label="arithmetic mean")
    left.plot(levels, [2 ** np.mean([r[v]["mean_log2"] for r in rows]) for v in levels], "o-",
              color=NAVY, lw=2, ms=8, label="geometric mean")
    left.axhline(1, color=GREY, ls="--", lw=1.2)
    left.set_yscale("log")
    fixed_ticks(left.yaxis, [0.1, 1, 100, 1e4, 1e6], ["0.1", "1", "100", "10k", "1M"])
    left.set(xlim=(-0.3, 2.3), ylim=(0.05, 3e7), xlabel="Exposure to events",
             ylabel="Final capital / starting capital", title="Two measures of capital")
    left.legend(loc="upper left")
    shares, mean, sem, n = summary(load("insight"), "share_good", lambda r: r["effect_per_sd"])
    right.axhline(0, color="black", lw=1)
    right.plot(exact["shares"], exact["effect"], color=ORANGE, lw=2, label="exact expectation")
    right.errorbar(shares, mean, yerr=T95[n] * sem, color=NAVY, marker="o", ms=7, mfc="white",
                   mew=1.8, ls="none", capsize=3, label="simulation")
    right.axvline(exact["break_even"], ymax=0.62, color=GREY, ls=":", lw=1.6)
    right.text(0.772, -0.19, f"break-even\n{exact['break_even']:.3f}", color="#4A4A4A",
               fontsize=11, ha="right")
    right.set(xlim=(0.47, 0.93), ylim=(-0.27, 0.56), xlabel="Share of good events",
              ylabel="Effect of insight\n(doublings per SD)", title="Caution that backfires")
    right.legend(loc="upper right")
    letter(left, "a", -0.2)
    letter(right, "b", -0.2)
    save(fig, "fig7_reversals.png")


def graphical_abstract():
    """Three panels in the 2.5 : 1 format of Elsevier graphical abstracts."""
    big = {"font.size": 19, "axes.titlesize": 20, "axes.labelsize": 17, "legend.fontsize": 17,
           "xtick.labelsize": 17, "ytick.labelsize": 17}
    with plt.rc_context(big | {"savefig.bbox": None}):
        fig, (luck, gain, clock) = plt.subplots(
            1, 3, figsize=(13.28, 5.31), layout="constrained", width_ratios=(1.15, 1, 1.05))
        fig.suptitle("Knowing when you are lucky can beat knowing how talented you are",
                     fontsize=22, fontweight="bold", color=NAVY)
        fig.get_layout_engine().set(w_pad=0.15, h_pad=0.12, wspace=0.03)
        signs = np.array(load("streaks")[0]["signs"])[:14]
        for sign, color, marker in ((1, NAVY, "o"), (-1, ORANGE, "X")):
            person, step = np.nonzero(signs == sign)
            luck.scatter(step + 1, person + 1, s=52, c=color, marker=marker, lw=0,
                         label="gain" if sign == 1 else "loss")
        luck.legend(loc="upper right", ncols=2, columnspacing=0.8, handletextpad=0.1)
        luck.set(xlim=(-1, 82), ylim=(0.2, 17), yticks=[], xticks=[1, 40, 80], ylabel="Agents",
                 xlabel="Career step", title="Repeated encounters")

        rows = [r for r in load("scaling") if r["settings"] == "short" and r["step"] == 0.5]
        retreat = np.mean([r["gain"]["symmetric"] for r in rows], 0)[
            rows[0]["durations"].index(27)]
        trait = np.mean([r["true"]["trait"] for r in load("memory")
                         if r["world"] == "symmetric" and r["step"] == 0.5])
        capital = 2 ** np.array([trait, retreat])
        bars = gain.bar(["Fixed by\ntalent", "27-step\nretreat"], capital, 0.62,
                        color=["#B8C4D1", NAVY])
        gain.bar_label(bars, [f"\u00d7{c:.2f}" for c in capital], fontsize=22, fontweight="bold",
                       padding=3)
        gain.set(ylim=(0, 8.6), yticks=[0, 2, 4, 6, 8], ylabel="Geometric mean capital ratio", xlabel="Symmetric model, d = 0.5, H = 80",
                 title=f"{capital[1]/capital[0]:.2f}-fold advantage")

        offset = load("scaling_summary")[0]["fit"]["offset"]
        for n_events, color, marker in zip((125, 250, 500, 1000),
                                           ("#0B2A4F", "#1B4F8A", "#D9660A", "#F0A868"), "osD^"):
            steps, best = best_durations(str(n_events), "symmetric")
            size = steps[:7] ** 2 / 4
            clock.plot(scaling.payback_time(0.6, n_events=n_events) * size,
                       (best[0, :7] + offset) * size, marker, color=color, ms=10, mfc="white",
                       mew=2.4)
        clock.set_xscale("log")
        clock.set_yscale("log")
        for axis in (clock.xaxis, clock.yaxis):
            fixed_ticks(axis, [1, 10, 100], ["1", "10", "100"])
        clock.set(xlabel=r"Payback time $t_p$ / $τ$", ylabel=r"Shifted duration $(h^* + 2.2)$ / $τ$",
                  title="Two clocks, one curve")
        clock.text(0.04, 0.8, "4 densities, 7 speeds\nH = 640", transform=clock.transAxes, fontsize=17)
        fig.savefig(HERE / "figures" / "graphical_abstract.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    for draw in (figure1, figure2, figure3, figure4, figure5, figure6, figure7,
                 graphical_abstract):
        draw()
