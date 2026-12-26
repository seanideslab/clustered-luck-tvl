# Clustered luck in the Talent versus Luck model

Code and data for the paper "Knowing when you are lucky can beat knowing how talented you are: Fluctuations and memory in the Talent versus Luck model".

In the Talent versus Luck model (Pluchino, Biondo and Rapisarda, 2018, [doi:10.1142/S0219525918500145](https://doi.org/10.1142/S0219525918500145)), events wander through space and linger near the same agents, so luck arrives in streaks. This repository predicts how much that recurrence hides talent, from random-walk return probabilities, and measures when one step of memory pays.

## Reproduce

```
pip install -r requirements.txt
python experiments.py      # writes results/*.json; about 15 minutes on 4 cores
python make_figures.py     # writes figures/*.png
```

To run one experiment, name it: `python experiments.py memory`. Seeds are fixed. The results in `results/` are the ones used in the paper, so the figures can be redrawn without running the simulations.

## Contents

| File | Purpose |
| --- | --- |
| `model.py` | The model: wandering or scattered events, symmetric luck, TvL-W traits, exposure |
| `memory.py` | Exposure rules compared on common event paths, in true and in shuffled order |
| `tvl_spectral_check.py` | Independent theory: Fano factor from return probabilities, checked against the 16 simulated settings |
| `experiments.py` | Every simulation in the paper |
| `make_figures.py` | Figures 1 to 4 |

| Result | Used in |
| --- | --- |
| `variance_law.json` | Table 1 |
| `lifetimes.json` | Figure 2, simulation |
| `spectral.json` | Table 1 and Figure 2, theory |
| `streaks.json` | Figure 1 |
| `exposure.json` | Figure 4a |
| `memory.json` | Table 2 and Figure 3 |
| `insight.json` | Figure 4b |
| `champion.json` | Section 2, Validation |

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
