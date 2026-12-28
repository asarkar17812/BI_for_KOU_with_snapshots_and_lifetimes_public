# Scripts

Five scripts make the numbers, tables and figures in the report. The commands are under [Running it](../README.md#running-it) in the main README. Results go to `results/` and figures to `figures/`, both in this folder.

| In the code | In the report |
|---|---|
| `n`, the number of snapshots | $n_x$ |
| `m`, the number of lifetimes | $n_\tau$ |
| `a_n` and `b_m` | $b_x$ and $b_\tau$ |
| `C` in the sampler, the number of chains | no symbol (the report's $C$ is the proposal covariance) |

The main README calls the isotropic sampler plain and the preconditioned one stretched. Section, equation and table numbers are the report's, except that the comment lines in `tables.tex` say "Table 3" and "Table 4" for its Tables 2 and 3. RWMH is random-walk Metropolis–Hastings, ESS is effective sample size, and MCSE is Monte Carlo standard error.

## `ou_inverse.py`

The library that `run_experiments.py`, `check_mcse.py` and `diagnose.py` import. It runs nothing on its own and uses no files.

### Model and posterior

- `omega(eps)` and `decay_rate(V0, eps)` give $\omega = \sqrt{1 + 2\varepsilon}$ and $\Lambda_u = V_0 + (\omega - 1)/2$.
- `a_n(n)` and `b_m(m)` are the constants that center the noise, $\psi(n/2) - \log(n/2)$ and $\log m - \psi(m)$, where $\psi$ is the digamma function.
- `forward(u, n, m)` is the forward map $G(u)$, with one component when `m = 0` and two otherwise.
- `log_nu(eta, n, m)` is the log density of the noise $\eta$, built from the log chi-square and log Gamma laws.
- `log_prior(u)` is the uniform prior on $[0,2] \times [0,5]$, and $-\infty$ outside that box.
- `log_posterior(u, y, n, m)` is the unnormalized log posterior, `log_nu` at $y - G(u)$ plus `log_prior`.
- `simulate(u_true, n, m, rng)` draws the data and returns $y = (\log S, -\log\bar\tau)$, where $S$ is the mean squared snapshot and $\bar\tau$ the mean lifetime.

### Grid posterior

- `grid_posterior(y, n, m, n_v=200, n_e=200)` evaluates the posterior at the cell midpoints of the box and normalizes it with a midpoint sum (Algorithm 1).
- `grid_summary(v, e, p)` returns the marginals of $V_0$ and $\varepsilon$, their means, standard deviations and 5%, 50% and 95% quantiles, and their correlation. It uses `_marginal_summary`, which treats each marginal as piecewise constant, and `grid_correlation`.
- `grid_external_fraction(v, e, p)` gives the quantiles of $V_0/\Lambda_u$, from the cell masses sorted by its value at each midpoint.

### Random-walk Metropolis–Hastings

- `rwmh(y, n, m, u0, step, n_steps, rng, chol=None)` runs many independent chains at once, one for each row of `y`, with proposal $\mathcal{N}(u, \beta L L^\top)$. Here `step` is $\beta^{1/2}$ and `chol` is $L$, the Cholesky factor of the proposal covariance (`None` gives the isotropic proposal). It returns the chains, of shape `(n_steps + 1, chains, 2)`, and the acceptance rate of each.
- `tune_step(...)` is the tuning stage of Algorithm 2. It starts each chain from the prior and moves $\log\beta^{1/2}$ by $(a - 0.3)/\sqrt{t}$ for 2000 steps, where $a$ is the acceptance probability.
- `_noise` draws the proposal increments for both, $\xi$ or $L\xi$.

### Convergence diagnostics

These follow Vehtari et al. (2021), cited in the main README.

- `rhat(x)` is the rank-normalized split R-hat, the larger of the bulk and folded values.
- `ess_bulk(x)` is the bulk ESS, and `ess_tail(x)` is the tail ESS, the smaller of the ESS of the indicators at the 5% and 95% quantiles.
- `ess_basic(x)` is the split-chain ESS of `x` itself, without rank normalization. `mcse_sd` uses it on the squared deviations.
- `mcse_quantile(x, prob)` is the MCSE of a quantile, from Section 4.4 of their paper.
- The helpers are `_split` (halves each chain), `_rank_normalize`, `_rhat`, and `_ess` (autocovariances by FFT, truncated with Geyer's initial positive and monotone sequence).

### Tied ranks

`_rank_normalize` gives tied draws distinct ranks, whereas Vehtari et al. use average ranks. A Metropolis–Hastings chain is full of ties, since a rejected proposal repeats the current state. That is about 70% of the draws here, or 40% for the preconditioned sampler at $n_\tau = 10^4$.

Recomputing every chain with `scipy.stats.rankdata(method="average")` changed R-hat by at most $2.4 \times 10^{-6}$ and the bulk ESS by at most about 0.02% in the settings that enter pooled statistics ($1.5 \times 10^{-4}$ and 0.2% at $n_\tau = 10^4$). No data set went from passing to failing or back, so I kept this version.

The order of the ties is also why R-hat and the bulk ESS can differ in their last digits between machines, even though the chains agree to within rounding.

## `run_experiments.py`

Runs both experiments. Experiment 1 is snapshots only, and Experiment 2 adds lifetimes to 1,000 snapshots. The script reads nothing, and writes `summary.json` (every estimate and diagnostic, per data set) and one `samples_n{n}_m{m}.npz` per setting (the grid posterior and every tenth step of the four isotropic chains, for the first data set).

The constants fix the design (Table 4): `U_TRUE`, the nine `SETTINGS` as `(n, m)` pairs, the settings in `PRECOND` that also get the preconditioned sampler, `N_DATA = 20` data sets, `N_CHAINS = 4` chains of `N_STEPS = 20000` steps with a burn-in of `BURN = 2000`, and the extra $800 \times 800$ grid in `FINEST`. `make_figures.py` has its own copy of the true values and settings, so read [Changing the design](#changing-the-design) before you change any of these.

- `main()` loops over the settings, saves the files, and prints a line per sampler and setting.
- `run_setting(j, n, m)` draws the 20 data sets of setting `j` with seed `1000 + j`, computes the grid posterior of each (with the $400 \times 400$ check, and the $800 \times 800$ one where it applies), and runs isotropic RWMH on all of them at once with the same random stream. In the settings in `PRECOND` it then runs the preconditioned sampler on the same data sets with seed `3000 + j`.
- `sample(Y, n, m, rng, chol=None)` tunes the step, averages it over each data set's four chains, starts fresh chains from the prior, runs them, and drops the burn-in.
- `summarize(post, cs, step, acc, m)` gives the results for one data set: means, standard deviations, quantiles, R-hat, bulk and tail ESS, every MCSE, and each chain's acceptance rate and means. With snapshots only, it also thins the $V_0$ samples to about one per effective sample and runs the Kolmogorov–Smirnov test against $\mathrm{U}(0,2)$.
- `grid_all(y, n, m, size)` collects the grid summaries, with the external fraction $V_0/\Lambda_u$ when there are lifetimes.
- `mcse_mean(x, ess)` is the MCSE of a mean. It is called with the bulk ESS as an approximation (Section 4.3), which `check_mcse.py` tests.
- `mcse_sd(x)` is the delta-method MCSE of a standard deviation, which uses the ESS of the squared deviations.
- `precond_cov(n, m)` is the fixed proposal covariance $C$, taken from the analysis at the true values and never from the grid: $\mathrm{diag}(1/3, 72/n)$ with snapshots only, and the matrix (8) with lifetimes.

## `check_mcse.py`

Checks that the MCSEs are the right size, by repeating the sampler. It reads nothing and writes `mcse_check.json`. The folder `results/` has to exist already, or it stops with an error at the very end.

- `check_setting(j, n, m, sampler)` redraws the same 20 data sets (same seed, drawn first) and repeats the sampler `K = 10` times independently on each, with seed `2000 + j` for isotropic RWMH and `4000 + j` for the preconditioned sampler. For the means and standard deviations of $V_0$ and $\varepsilon$, the spread of the ten estimates is the actual Monte Carlo error, so it is compared with the median reported MCSE, and $z = (\text{RWMH} - \text{grid})/\text{MCSE}$ is pooled over all $10 \times 20$ runs.
- `main()` goes through the settings in `CHECK`: all but $n_\tau = 10^4$ for isotropic RWMH, and Experiment 1 and $n_\tau = 10^3$ for the preconditioned sampler.

## `make_figures.py`

Makes the four figures and the rows of Tables 2 and 3. It reads what the two scripts above wrote, and writes four PDFs and `tables.tex`.

- `fig_posteriors`, `fig_snapshots_only`, `fig_widths` and `fig_agreement` make Figures 1 to 4.
- `tables(S)` writes and prints the table rows, followed by the output of `text_numbers`.
- `text_numbers(S)` gives the numbers quoted in Sections 5 and 6 as comment lines, along with what each one pools. The few that `diagnose.py` prints are not among them.
- `passes(x)` is the rule for a data set to pass: R-hat below 1.01, and every bulk and tail ESS above 400.
- `settings(S, key)` says which settings a sampler ran in, and which of them are pooled.
- `zvals` and `pooled` give the standardized differences against the grid, and `zline` sums them up in one line.
- `predicted_cov(n, m)` is the same $C$ as `precond_cov`, `load(n, m)` opens the saved samples of one setting, and `main()` runs everything.

`EXCLUDED` leaves $n_\tau = 10^4$ out of every pooled statistic for both samplers. This was decided after pilot runs showed both failing there, and Section 5.4 gives the reasons. Within every other setting all 20 data sets are pooled, with the values for the passing data sets alone also given where some fail.

## `diagnose.py`

Reruns two diagnostics behind Sections 5.4 and 5.5. It reads `summary.json` and prints what it finds, without changing any saved result.

- `tuning(S)` reruns the tuning stage of the preconditioned sampler at $n_\tau = 10^4$ with the same seeds and data, and keeps each chain's own tuned step and its position at the end. It checks the steps against `tune_step` and the saved results, and relates them to the data sets that fail.
- `pairing()` reruns the preconditioned repeats of `check_mcse.py` at $n_\tau = 10^3$ and reports how the standardized differences of $V_0$ and $\varepsilon$ are correlated.
- `passes(x)` is the same rule as in `make_figures.py`.

## Changing the design

After any change, rerun `check_mcse.py` as well as `run_experiments.py`, or `tables.tex` will still quote the old checks.

- **Number of data sets:** change `N_DATA`. The figures and table rows follow, but the comment lines in `tables.tex` still assume 20 per setting, so with five data sets a full pass reads "5/20".
- **Another setting:** add it at the end of `SETTINGS`, because the seeds, `PRECOND`, `CHECK` in `check_mcse.py` and `diagnose.py` all go by position. It then counts in Figure 4 and the pooled numbers, so if it doesn't converge, add it to `EXCLUDED` in `make_figures.py`. It gets no MCSE check and no preconditioned run until you add its position to `CHECK` and `PRECOND`. Table 2 and Figure 2 are fixed to the three settings of Experiment 1, and `tables.tex` counts any other one under Experiment 2. Table 3 and Figure 3 are only for 1,000 snapshots. To include a new number of lifetimes there, add it to `LIFETIMES`, and add a matching tick label in `fig_widths`, both in `make_figures.py`.
- **True values:** change `U_TRUE` in both `run_experiments.py` and `make_figures.py`. The `1/m`, 4.5, 18 and 72 in `precond_cov` and throughout `make_figures.py` hold only for $V_0 = 0.5$ and $\varepsilon = 1.5$, so work them out again from the matrix $A$ in Section 2.4. The flat-prior prediction in `text_numbers` also has these values built in, and in general it is $\Lambda_u (m + 1)/(m - 1) - (\omega - 1)/2$. If you leave them as they are, the predictions will be wrong and the preconditioned sampler will keep its old shape, without any error.
