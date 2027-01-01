# Clustered luck in the Talent versus Luck model

Code and data for the paper "Knowing when you are lucky can beat knowing how talented you are: Fluctuations and memory in the Talent versus Luck model".

In the Talent versus Luck model (Pluchino, Biondo and Rapisarda, 2018, [doi:10.1142/S0219525918500145](https://doi.org/10.1142/S0219525918500145)), events wander through space and linger near the same agents, so luck arrives in streaks. This repository predicts how much that recurrence hides talent, from random-walk return probabilities, and shows how long the last loss is worth remembering: the best duration follows from the diffusion time of the events and the payback time of a loss.

## Reproduce

```
pip install -r requirements.txt
python experiments.py      # writes results/*.json
python information.py      # talent and memory on equal terms
python information_models.py # larger menus and other models for the informed agent
python kernel_check.py    # Appendix A by direct simulation of walks
python slow_events.py      # events slower than any used in the fit
python talent_clock.py     # best retreat of each talent band
python closure_check.py    # renewal theory: probabilities and convergence
python statistics_remainder.py # remainder of Table 2
python growth_rate.py       # growth rates of Section 5
python statistics_checks.py # standard errors, timing and surroundings, filter, career length
python clock_checks.py     # tests of the scaling form, after the scripts above
python make_figures.py     # writes figures/*.png
```

To run one experiment, name it: `python experiments.py memory`. Seeds are fixed. The results in `results/` are the ones used in the paper, so the figures can be redrawn without running the simulations.

## Manuscript checks

Run from this directory. The supplied JSON files suffice for redrawing figures and checking the selected results. The original simulation dependency pins remain in requirements.txt. For the additional checks and figure revisions we used Python 3.12.16 and the separate requirements-checks.txt. Use one environment at a time.

```bash
python -m pip install -r requirements-checks.txt
python make_figures.py
python validation.py
python risk_check.py
OPENBLAS_NUM_THREADS=1 python radial_check.py
```

- Tables 8 and 9 use risk_populations.csv and risk_contrasts.csv. For each of 20 populations the script replays 1,000 agents over 30 careers on common paths at d = 2 and H = 80. It checks every mean and population SD against talent_bands.json. The fresh_risk files repeat the trait and nine-step rules with the independent population and path seeds in fresh_durations.json. Each of the 20 overall growth differences must agree with that file within 1e-9.
- low, middle and high use cut points 0.5 and 0.7 with equality assigned to the higher band. All summaries give populations equal weight. The SD uses divisor n. Loss is L < 0, severe is L ≤ −3, unchanged is L = 0, gain is L > 0, large_gain is L ≥ 3, q05 is the fifth percentile. Rates are fractions. Multiply by 100 to obtain percentages or differences in percentage points. The unadjusted 95% t intervals use paired differences across 20 populations. These are exploratory comparisons.
- radial_check.csv contains log2 of the expected terminal capital ratio at T = 0.6. The original solver samples directions. The angular_CDF method integrates the conditional angular distribution analytically and averages over squared initial radius by Gauss–Legendre quadrature. The points column counts directions for the former and quadrature nodes for the latter. Section 5 reports the refined angular_CDF estimates. The check varies spacing, truncation radius and quadrature order. It does not certify a numerical error bound.
- Figure 7b uses the average expected-growth regression over eight populations. Its vertical reference is a separate 400,000-profile crossing. The graphical abstract uses 80 steps for the capital comparison and 640 for the rescaled duration panel.
- For the other checks run python geometry.py, python check.py and python horizon.py. Some scripts overwrite the CSV outputs. Keep an untouched copy to compare runs.

## Contents

| File | Purpose |
| --- | --- |
| `model.py` | The model: wandering or scattered events, symmetric luck, TvL-W traits, exposure |
| `memory.py` | Exposure rules compared on common event paths, in true and in shuffled order |
| `tvl_spectral_check.py` | Independent theory: Fano factor from return probabilities, checked against the 16 simulated settings |
| `scaling.py` | Any response duration, event density and career length; payback time, collapse and exponents |
| `memory_theory.py` | Renewal theory of the best duration of a retreat, without fitted parameters. The `product` closure treats triggers by different events as independent, the `floor` closure lets them overlap as little as probabilities allow, max(0, 1 - f - S). The older `sum` closure omits the floor and can give negative contact probabilities. It is kept for comparison |
| `experiments.py` | The simulations of the baseline, the memory rules and the scaling law |
| `extra.py` | Talent bands and hybrid rule, two event speeds, fresh populations |
| `reversals.py` | Fixed-exposure expectations and the original radial solver for Section 5 |
| `validation.py` | Table 6, held-out predictions (`holdout.csv`) and both closures against simulation; output in `validation.txt` |
| `information.py` | Four agents who know or do not know their traits and may or may not answer a loss (Table 7, Figure 6a and b) |
| `information_models.py` | The value of talent with 19, 53 and 73 rules and three models of the gains (Table 12) |
| `kernel_check.py` | Return kernel and trigger age of Appendix A against simulated walks |
| `slow_events.py`, `talent_clock.py`, `clock_checks.py` | Offset counterexample, restricted fits, the test without an offset and the payback time of each talent (Figure 5) |
| `closure_check.py` | Negative values of 1 - f - S and convergence in radius and annulus width (Table 10) |
| `statistics_checks.py` | Standard errors (Table 11), timing and surroundings (Table 2), filtered losses by talent, career length |
| `statistics_remainder.py` | Remainder of Table 2 split by talent, and with the recovery cost removed (Section 4.2) |
| `growth_rate.py` | Largest growth rate of expected capital for one good event, by radius (Section 5) |
| `make_figures.py` | Figures 1 to 7 and the graphical abstract |
| `geometry.py` | One-step return probabilities of Section 4.1 (`geometry.csv`) |
| `replay.py`, `check.py` | Recovery cost removed, paired contrasts, convergence and variance checks (`recovery.csv`, `paired.csv`, `convergence.csv`, `variance_check.csv`); Table 4 |
| `horizon.py` | Response durations of Table 5 (`duration.csv`, `duration_summary.csv`) |

| Result | Used in |
| --- | --- |
| `variance_law.json` | Table 1 |
| `lifetimes.json` | Figure 2, simulation |
| `spectral.json` | Table 1 and Figure 2, theory |
| `streaks.json` | Figure 1 |
| `exposure.json` | Figure 7a |
| `memory.json` | Table 3 and Figure 3 |
| `insight.json` | Figure 7b, simulation |
| `scaling.json` | Figure 4 and Table 6, simulation |
| `scaling_theory.json` | Figure 4 and Table 6, theory |
| `scaling_summary.json` | Offset, exponents, collapse measures and the prediction at 125 events |
| `talent_bands.json` | Table 8 and Section 4.7: rules by talent, hybrid rule, spread of outcomes |
| `encounter_mix.json` | Section 4.7: good and bad encounters of low-talent agents while seeking |
| `no_returns.json` | Section 4.5: theory when events that leave never come back |
| `two_speeds.json` | Figure 6c: good and bad events with different step lengths |
| `fresh_durations.json` | Section 4.5: chosen durations in 20 populations not used before |
| `reversals.json` | Section 5 and Figure 7b: insight regression and original radial estimates |
| `information.json` | Table 7 and Figure 6a and b |
| `slow_events.json`, `talent_clock.json`, `clock_checks.json` | Section 4.5, Section 4.7 and Figure 5 |
| `closure_check.json` | Table 10 |
| `remainder.json`, `growth_rate.json` | Section 4.2 and Section 5 |
| `errors.json`, `environment.json`, `filter.json`, `horizon.json` | Table 11, Table 2, Section 4.7 and Section 4.5 |
| `champion.json` | Section 2, Validation |

## Settings in `scaling.json`

`125`, `250`, `500` and `1000` are the numbers of events in careers of 640 steps. `short` has 500 events and 80 steps. `clean` is TvL-W with 500 events and 640 steps, where only net losses above 0.2 doublings trigger a retreat, so an isolated retry fee does not trigger retreat. Duration 0 means that the agent never responds.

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
