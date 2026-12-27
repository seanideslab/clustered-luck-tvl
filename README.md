# Clustered luck in the Talent versus Luck model

Code and data for the paper "Knowing when you are lucky can beat knowing how talented you are: Fluctuations and memory in the Talent versus Luck model".

In the Talent versus Luck model (Pluchino, Biondo and Rapisarda, 2018, [doi:10.1142/S0219525918500145](https://doi.org/10.1142/S0219525918500145)), events wander through space and linger near the same agents, so luck arrives in streaks. This repository predicts how much that recurrence hides talent, from random-walk return probabilities, and shows how long the last loss is worth remembering: the best duration follows from the diffusion time of the events and the payback time of a loss.

## Reproduce

```
pip install -r requirements.txt
python experiments.py      # writes results/*.json
python make_figures.py     # writes figures/*.png
```

To run one experiment, name it: `python experiments.py memory`. Seeds are fixed. The results in `results/` are the ones used in the paper, so the figures can be redrawn without running the simulations.

## Contents

| File | Purpose |
| --- | --- |
| `model.py` | The model: wandering or scattered events, symmetric luck, TvL-W traits, exposure |
| `memory.py` | Exposure rules compared on common event paths, in true and in shuffled order |
| `tvl_spectral_check.py` | Independent theory: Fano factor from return probabilities, checked against the 16 simulated settings |
| `scaling.py` | Any response duration, event density and career length; payback time, collapse and exponents |
| `memory_theory.py` | Renewal theory of the best duration of a retreat, without fitted parameters. The `product` closure treats triggers by different events as independent, the `sum` closure as mutually exclusive |
| `experiments.py` | The simulations of the baseline, the memory rules and the scaling law |
| `extra.py` | Talent bands and hybrid rule, two event speeds, fresh populations |
| `reversals.py` | Exact expectations of Section 5 |
| `validation.py` | Table 5, held-out predictions (`holdout.csv`) and both closures against simulation; output in `validation.txt` |
| `make_figures.py` | Figures 1 to 6 and the graphical abstract |
| `geometry.py` | One-step return probabilities of Section 4.1 (`geometry.csv`) |
| `replay.py`, `check.py` | Recovery cost removed, paired contrasts, convergence and variance checks (`recovery.csv`, `paired.csv`, `convergence.csv`, `variance_check.csv`); Table 3 |
| `horizon.py` | Response durations of Table 4 (`duration.csv`, `duration_summary.csv`) |

| Result | Used in |
| --- | --- |
| `variance_law.json` | Table 1 |
| `lifetimes.json` | Figure 2, simulation |
| `spectral.json` | Table 1 and Figure 2, theory |
| `streaks.json` | Figure 1 |
| `exposure.json` | Figure 6a |
| `memory.json` | Table 2 and Figure 3 |
| `insight.json` | Figure 6b, simulation |
| `scaling.json` | Figure 4 and Table 5, simulation |
| `scaling_theory.json` | Figure 4 and Table 5, theory |
| `scaling_summary.json` | Offset, exponents, collapse measures and the prediction at 125 events |
| `talent_bands.json` | Table 6 and Figure 5a: rules by talent, hybrid rule, spread of outcomes |
| `two_speeds.json` | Figure 5b: good and bad events with different step lengths |
| `fresh_durations.json` | Section 4.5: chosen durations in 20 populations not used before |
| `reversals.json` | Section 5 and Figure 6b: exact break-even of insight and expected capital |
| `champion.json` | Section 2, Validation |

## Settings in `scaling.json`

`125`, `250`, `500` and `1000` are the numbers of events in careers of 640 steps. `short` has 500 events and 80 steps. `clean` is TvL-W with 500 events and 640 steps, where only net losses above 0.2 doublings trigger a retreat, so retry fees do not count. Duration 0 means that the agent never responds.

## Units

Success is `log2(final capital / initial capital)`, so 1 is one doubling. Typical capital is the geometric mean, 2 raised to the mean of that value.

## Rules in `memory.json`

| Name | Exposure |
| --- | --- |
| `avoid`, `passive`, `seek` | Fixed: radius 0.5, 1 or 2 |
| `trait` | The best fixed exposure for each agent's own traits, recovery cost included |
| `trait_no_recovery` | The same between avoiding and seeking, ignoring the recovery cost |
| `retreat` | Avoid for one step after a loss, otherwise seek |
| `advance` | Seek for one step after a gain, otherwise avoid |
| `advance_passive` | Seek for one step after a gain, otherwise passive |
| `graded` | Avoid after a loss, passive after a neutral step, seek after a gain |
| `combined` | Avoid after a loss, seek after a gain, otherwise follow `trait` |
| `..._untimed` | The exposures that the rule chose, in random order |

`true` keeps the order of events. `shuffled` permutes the 80 steps of every agent, which keeps every contact and changes only its time.

To check the theory against the simulated variances: `python tvl_spectral_check.py --cutoff 5000 --repo .`

All data are simulated.

## License

MIT, see `LICENSE`.
