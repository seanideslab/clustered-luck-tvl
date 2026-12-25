# Clustered luck in the Talent versus Luck model

Code and data for the paper "Knowing when you are lucky beats knowing how talented you are: Clustered luck in the Talent versus Luck model".

In the Talent versus Luck model (Pluchino, Biondo and Rapisarda, 2018, [doi:10.1142/S0219525918500145](https://doi.org/10.1142/S0219525918500145)), events wander through space and linger near the same agents, so luck arrives in streaks. This repository measures how much that clustering hides talent, and what agents gain by reading it.

## Reproduce

```
pip install -r requirements.txt
python experiments.py      # writes results/*.json; about 10 minutes on 4 cores
python make_figures.py     # writes figures/*.png
```

To run one experiment, name it: `python experiments.py advantage`. Seeds are fixed. The results in `results/` are the ones used in the paper, so the figures can be redrawn without running the simulations.

## Contents

| File | Purpose |
| --- | --- |
| `model.py` | The model: wandering or scattered events, symmetric luck, TvL-W traits, exposure |
| `experiments.py` | Every simulation in the paper |
| `make_figures.py` | Figures 1 to 4 |

| Result | Used in |
| --- | --- |
| `variance_law.json` | Table 1 |
| `lifetimes.json` | Figure 2 |
| `streaks.json` | Figure 1 |
| `exposure.json` | Figure 4a |
| `rules.json` | Section 4 and Limitations: all rules, wandering against scattered events |
| `advantage.json` | Figure 3 |
| `insight.json` | Figure 4b |
| `champion.json` | Section 2, Validation |

## Units

Success is `log2(final capital / initial capital)`, so 1 is one doubling. Typical capital is the geometric mean, 2 raised to the mean of that value. `luck` is the rule that avoids events for one step after a loss and otherwise seeks them. `talent` is the rule that fixes exposure by each agent's own expected drift. `combined` uses both.

All data are simulated.

## License

MIT, see `LICENSE`.
