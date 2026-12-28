# Checks against theory

Scripts that check giglib's simulators against population-genetic theory: each runs a
simulation (or replicates of one) and prints what it measures next to what theory predicts.
Like the other evaluation scripts, they are run by hand, not as unit tests, and use giglib from
this checkout. Most settings have a `--quick` option for a small smoke test.

Each replicate is independent, so scripts with `--replicates` run them in parallel
(`--processes`, by default one per CPU, but no more than the replicates): on a machine with many cores, more replicates, or more
settings, cost little extra time.

| Script | Theory |
|---|---|
| `te_growth.py` | With no selection, the expected number of competent copies of a transposable element per genome is multiplied by $(1 + u - v)e^{-\mu L}$ each generation (transposition rate $u$, excision rate $v$, mutation rate $\mu$ per position, element length $L$). This assumes a mutated copy stays dead, as in `DTWF_TE_mark_sim` (`--simulator mark`, the default); in `DTWF_TE_sim` (`--simulator repair`) dead copies are resurrectable by recombination, so copies may be a little more numerous. It also assumes no copy is broken: a new copy landing inside another breaks it, as does a crossover within a copy that is missing from the other genome or different in it, but both are rare if the copies are a small part of the genome. |
| `te_equilibrium.py` | Under excision and selection (fitness $e^{-a n - b n^2 / 2}$), copy number settles where $u - v = (a + b \bar n) V_n / \bar n$, or at $(u - v - a) / b$ if the variance equals the mean, which is a positive number of copies only if $u - v > a$ (see "Excision and selection: containing copy number" in the simulators design note). Both are approximations for weak selection and small rates, in a large population. |

```
python evaluation/theory/te_growth.py                                   # 20 replicates, growth
python evaluation/theory/te_growth.py -u 0.02 -v 0.05 --copies 20       # decline
python evaluation/theory/te_growth.py --copies 20 --mu 0.002 --simulator repair   # with mutation
python evaluation/theory/te_equilibrium.py
```

## Findings

| Finding | PR |
|---|---|
| Growth with no selection (`te_growth.py`, 20 replicates of 100 diploids, 100 kb, an element of 30 bp, 50 generations, about 20 s on 10 cores). With $u = 0.05$, $v = 0.02$ from 5 copies, the mean per genome follows the prediction to within about one standard error (22.4 ± 0.9 at generation 50, against 21.9). With $u = 0.02$, $v = 0.05$ from 20 copies, 20 replicates were a little below the prediction from generation 20 on (4.03 ± 0.14 at generation 50, against 4.36), but with 100 replicates the mean follows it (4.365 ± 0.078), so that was chance. Excision alone ($u = 0$, $v = 0.05$, 100 replicates) also follows $20 \times 0.95^t$ (1.570 ± 0.035 at generation 50, against 1.539, and within 2.4 standard errors, either side, at every generation), and with $u = v = 0$ every genome keeps its 20 copies | |
| Growth with mutation (`te_growth.py --replicates 100 --copies 20 --mu 0.002`, so $(1 + u - v)e^{-\mu L} = 0.970$, otherwise as above): both simulators follow the prediction, 4.325 ± 0.090 (`DTWF_TE_mark_sim`, 98 s on 10 cores) and 4.364 ± 0.077 (`DTWF_TE_sim`, 133 s) at generation 50, against 4.365, and within 1.3 standard errors at every generation. So repair by recombination makes no detectable difference here: it needs a crossover within a copy at the same place in both parents' genomes, at least one of them mutated, such that the child inherits only unmutated pieces (which can be the unmutated part of one mutated copy and the rest of a competent one), and crossovers within copies are rare with one crossover per meiosis over 100 kb | |
| Equilibrium under selection (`te_equilibrium.py`, 200 diploids, 20 kb, $u = 0.1$, $v = 0.02$, $a = 0$, $b = 0.008$, 200 generations, 45 s): the mean settles at about 6 per individual, not the 10 predicted if the variance equals the mean, as the variance is 1.3 to 1.8 times the mean (from linkage, see the design note); the prediction from the observed variance is about 6 to 8 | |
