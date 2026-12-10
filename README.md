# Bayesian Inference for Killed Ornstein–Uhlenbeck Processes Given Snapshots and Lifetimes

This repo contains the final project materials for the course "Machine Learning for Inverse Problems and Data Assimilation" taught by Andrew M. Stuart at NYU Courant in Fall 2026. The report itself is available at [`as17812_MLforIP&DA_final_writeup.pdf`](as17812_MLforIP%26DA_final_writeup.pdf).

The main goal of this project is to identify what snapshots and lifetimes can and cannot tell us about a population near a saddle-node bifurcation, how that identifiability is realized geometrically in the posterior, and how that geometry in turn affects a Random-Walk Metropolis–Hastings (RWMH) sampler. The unknown parameters are $u = (V_0, \epsilon) \in \mathbb{R}_{\geq 0} \times \mathbb{R}_{\geq 0}$. Note that $V_0$ denotes the external, state-independent hazard (catastrophes that strike regardless of the population's state), while $\epsilon$ denotes the strength of the internal, state-dependent hazard $\epsilon x^2$, which grows as a replicate moves away from its equilibrium and toward the collapse threshold.

We introduce two types of data that are commonly seen amongst replicate population experiments. A *snapshot* is the state of a replicate that is still alive long after it started, and a *lifetime* is the time it takes a replicate started from the population's quasi-stationary distribution (QSD) to collapse. Snapshots are cheap, since one census gives us many of them, while each lifetime costs us a full run to collapse, so a natural question is how much each kind of data is actually worth.

To do this, we start from the saddle-node normal form $dX_t = (r - X_t^2)\,dt + \sqrt{2D}\,dB_t$ over $\mathbb{R}$, which models a population as a stochastic system evolving in time $t \in \mathbb{R}_{\geq 0}$. Here $r \in \mathbb{R}_{> 0}$ is the distance to the fold, the stable equilibrium is $x^* = \sqrt{r}$ (where $r - x^2 = 0$), and the collapse threshold is $-\sqrt{r}$. Linearizing at the equilibrium and rescaling time and length gives us an Ornstein–Uhlenbeck process, and putting the losses back in as killing gives the sub-Markovian diffusion over which we pose the Bayesian inverse problem

$$
dX_t = -X_t\,dt + dB_t \qquad \text{killed at rate } V(x) = V_0 + \epsilon x^2
$$

In these units the threshold lies $2r^{3/4}/\sqrt{D}$ away from the equilibrium, so a larger $\epsilon$ roughly corresponds to a population that is closer to the fold.

We also use the fact that this killed process is explicitly solvable. With $\omega = \sqrt{1 + 2\epsilon}$, its QSD and decay rate are

$$
\alpha_u = \mathcal{N}\big(0, (1+\omega)^{-1}\big) \qquad \Lambda_u = V_0 + \tfrac{1}{2}(\omega - 1)
$$

so snapshots are draws from $\alpha_u$ and lifetimes are draws from $\mathrm{Exp}(\Lambda_u)$. Note that $V_0$ shifts the decay rate without changing the QSD, so snapshots alone cannot see it at all: with snapshots only, the posterior of $V_0$ is exactly its prior. The sufficient statistics $S = \frac{1}{n_x}\sum_i x_i^2$ and $\bar\tau = \frac{1}{n_\tau}\sum_j \tau_j$ reduce the data to $y = (\log S, -\log\bar\tau) = G(u) + \eta$, where $G$ is deterministic and $\eta$ is an exactly known, non-Gaussian noise that does not depend on $u$, which puts the problem in the additive-noise framework of the course. Linearizing $G$ at the truth $u_{\text{true}} = (\tfrac12, \tfrac32)$ then predicts a posterior variance of $V_0$ of about

$$
\Sigma_{11} \approx \frac{1}{n_\tau} + \frac{4.5}{n_x}
$$

so past $n_\tau = n_x/4.5$, adding more lifetimes can at most halve it unless the snapshots grow too.

For the reference posterior $\pi^y$, recall that the prior is uniform on the rectangle $[0,2] \times [0,5] \subset \mathbb{R}^2_{\geq 0}$, so $\pi^y$ is supported on this compact set and we can compute it directly on a $200 \times 200$ midpoint grid, which we check against a $400 \times 400$ grid and, at $n_\tau = 10^4$, an $800 \times 800$ grid. We then compare the RWMH sampler of the course notes (Algorithm 15.2) against it, both with the isotropic proposal $\mathcal{N}(u, \beta I_2)$ and with a preconditioned proposal $\mathcal{N}(u, \beta C)$, where $C$ is the linear-Gaussian posterior covariance evaluated at $u_{\text{true}}$. This makes the preconditioned sampler an idealized benchmark, since the truth is unknown in practice.

## Discussion of Results

There are nine settings in total, each with 20 synthetic data sets at $u_{\text{true}}$. Experiment 1 uses snapshots only ($n_x = 10^2, 10^3, 10^4$), while Experiment 2 fixes $n_x = 10^3$ and adds $n_\tau = 10, 30, 100, 300, 1000, 10^4$ lifetimes.

**How much lifetimes are worth.** The grid posterior follows the prediction for $\Sigma_{11}^{1/2}$ within 4% at every $n_\tau$ from $10$ to $10^4$, and we can see both of its terms. Below the balance point $n_\tau = n_x/4.5 \approx 220$ the lifetime term dominates, although at $n_\tau = 100$ the snapshot term is already detectable about 7 standard errors away from the lifetime-only line. Above the balance point the snapshot term takes over, and a hundred times more lifetimes ($10^4$ against $100$) only narrow $\Sigma_{11}^{1/2}$ from $0.117$ to $0.068$, which is within 1.1% of the snapshot floor $(4.5/n_x)^{1/2} = 0.067$. Geometrically, the posterior collapses onto a curve of constant decay rate, and its correlation follows the prediction to within $0.021$ for $n_\tau \geq 30$, reaching $-0.988$ at $n_\tau = 10^4$. For the population itself, this means that the 90% posterior interval for the external fraction $V_0/\Lambda_u$ of the risk barely moves past the balance point, since its endpoints have medians between $0.37$ and $0.39$ and between $0.60$ and $0.61$ from $300$ to $10^4$ lifetimes.

**Snapshots only.** RWMH correctly leaves $V_0$ at its prior in all 60 data sets: its mean stays within $0.035$ of $1$, its standard deviation stays between $0.567$ and $0.585$ against the exact $1/\sqrt{3} \approx 0.577$, and the samples pass a Kolmogorov–Smirnov test against $\mathrm{U}(0,2)$ about as often as they should (4 of 60 below $0.05$, against 3 expected). The cost is efficiency. Since the isotropic step is set by the narrow direction $\epsilon$, it shrinks from $1.37$ to $0.29$ as $n_x$ grows from $10^2$ to $10^4$, and the median effective sample size (ESS) for $V_0$ falls from 9124 to 1212. The preconditioned proposal removes this slowdown, with a median ESS for $V_0$ of 8652, 8217 and 8102.

**Sampling with lifetimes.** With lifetimes, isotropic RWMH matches the reference posterior within Monte Carlo error in every setting up to $n_\tau = 10^3$. Pooled over the eight settings other than $n_\tau = 10^4$ (Experiment 1 included), the 640 standardized differences for the means and standard deviations have mean $0.02$ and standard deviation $1.02$, with 93.8% of them in $[-2, 2]$, and ten independent repeats on every data set confirm that the reported Monte Carlo standard errors of the means and standard deviations have the right scale. The sampler still slows down as the posterior stretches along the curve of constant decay rate. At $n_\tau = 10^3$ it passes the convergence checks in 18 of 20 data sets, against 20 of 20 for the preconditioned sampler, which also has about ten times the ESS (9361 against 945 for $V_0$). At $n_\tau = 10^4$ neither converges reliably (0 and 13 of 20 pass), and `diagnose.py` ties the preconditioned failure to its tuning: 37 of the 80 tuning chains end near the edge $\epsilon = 5$ of the prior, where their steps collapse, and the 7 failing data sets are exactly the 7 with the smallest averaged step. We have not tested why those chains end at the edge, although the curvature of the curves of constant decay rate is the likely reason.

**What this says about sampling.** The two experiments are hard for isotropic RWMH in different ways. In Experiment 1 the snapshots contract $\epsilon$ and leave $V_0$ completely unconstrained, which is a structural nonidentifiability, while in Experiment 2 both parameters are identifiable but information accumulates at unequal rates in the directions across and along the curves of constant decay rate. In both cases the structure is known in advance, so it belongs in the proposal, and the exact answer in the direction the data cannot see (the prior) gives us a free check of the sampler.

## Scripts

All five scripts are in `scripts/`. In the code, `n` is the number of snapshots and `m` is the number of lifetimes ($n_x$ and $n_\tau$ in the report), and section, equation and table numbers refer to the report.

### `ou_inverse.py`

This is the library that the other four scripts import. It contains the model, the grid posterior, the sampler and the convergence diagnostics, and it does not run anything on its own.

- **Model and posterior.** `omega(eps)` and `decay_rate(V0, eps)` give $\omega = \sqrt{1 + 2\epsilon}$ and $\Lambda_u$. The centering constants of the noise are `a_n(n)` $= \psi(n/2) - \log(n/2)$ and `b_m(m)` $= \log m - \psi(m)$, written $b_x$ and $b_\tau$ in the report. `forward(u, n, m)` is the forward map $G(u)$, which returns one component when `m = 0` and two otherwise, and `log_nu(eta, n, m)` is the log density of the noise $\eta$, built from the log chi-square and log Gamma laws. `log_prior(u)` is the uniform prior on $[0,2] \times [0,5]$ (equal to $-\infty$ outside the box), and `log_posterior(u, y, n, m)` adds the two to give the unnormalized log posterior. Finally, `simulate(u_true, n, m, rng)` draws $n$ snapshots and $m$ lifetimes and returns $y = (\log S, -\log\bar\tau)$.
- **Grid posterior.** `grid_posterior(y, n, m, n_v=200, n_e=200)` evaluates the posterior at the cell midpoints of the box and normalizes it with a midpoint sum (Algorithm 1). `grid_summary(v, e, p)` returns the marginals of $V_0$ and $\epsilon$ together with their means, standard deviations and 5%, 50% and 95% quantiles (through `_marginal_summary`, which treats each marginal as piecewise constant), along with the correlation from `grid_correlation`. `grid_external_fraction(v, e, p)` gives the quantiles of $V_0/\Lambda_u$ from the cell masses, sorted by the value of $V_0/\Lambda_u$ at each midpoint.
- **Random-Walk Metropolis–Hastings.** `rwmh(y, n, m, u0, step, n_steps, rng, chol=None)` runs many independent chains at once, one for each row of `y`, with proposal $\mathcal{N}(u, \beta L L^\top)$, where `step` is $\beta^{1/2}$ and `chol` is the Cholesky factor $L$ of the proposal covariance (the identity, and so the isotropic proposal, when `chol=None`). It returns the chains, of shape `(n_steps + 1, chains, 2)`, and the acceptance rate of each chain. `tune_step(...)` is the tuning stage of Algorithm 2, which starts each chain from the prior and moves $\log\beta^{1/2}$ by $(a - 0.3)/\sqrt{t}$ for 2000 steps. `_noise` draws the proposal increments $\xi$ or $L\xi$ for both.
- **Convergence diagnostics.** These follow Vehtari et al. (2021). `rhat(x)` is the rank-normalized split $\widehat{R}$ (the larger of the bulk and folded values), while `ess_bulk(x)` and `ess_tail(x)` are the bulk ESS and the tail ESS (the smaller of the ESS of the indicators at the 5% and 95% quantiles). `ess_basic(x)` is the split-chain ESS of `x` itself without rank normalization, which we use for the squared deviations in the MCSE of a standard deviation, and `mcse_quantile(x, prob)` is the quantile MCSE of their Section 4.4. The helpers are `_split` (halve each chain), `_rhat`, and `_ess` (autocovariances by FFT, truncated with Geyer's initial positive and monotone sequence). Note that `_rank_normalize` gives tied draws distinct ranks, whereas Vehtari et al. use average ranks, and a Metropolis–Hastings chain is full of ties, since a rejected proposal repeats the current state (about 70% of the draws here). Recomputing every chain with `scipy.stats.rankdata(method="average")` changed $\widehat{R}$ by at most $2.4 \times 10^{-6}$ and the bulk ESS by at most 0.02% in the settings that enter pooled statistics ($1.5 \times 10^{-4}$ and 0.2% at $n_\tau = 10^4$), and it changed no data set's pass/fail status, so we kept this version. The tie order is also why $\widehat{R}$ and the bulk ESS can differ in their last digits between machines, even though the chains themselves agree.

### `run_experiments.py`

This script runs both experiments and saves everything that the report uses. Its constants fix the design (Table 4): `U_TRUE`, the nine `SETTINGS` as `(n, m)` pairs, the settings in `PRECOND` that also get the preconditioned sampler, `N_DATA = 20` data sets, `N_CHAINS = 4` chains of `N_STEPS = 20000` steps with a burn-in of `BURN = 2000`, and the extra $800 \times 800$ grid in `FINEST`.

- `run_setting(j, n, m)` draws the 20 data sets of setting `j` with seed `1000 + j`, computes the grid posterior of each (with the $400 \times 400$ check, and the $800 \times 800$ one where it applies), and runs isotropic RWMH on all of them at once with the same random stream. In the settings in `PRECOND` it then runs the preconditioned sampler on the same data sets with seed `3000 + j`.
- `sample(Y, n, m, rng, chol=None)` tunes the step, averages it over each data set's four chains, starts fresh chains from the prior, runs them, and drops the burn-in.
- `summarize(post, cs, step, acc, m)` gives the estimates and diagnostics for one data set: the means, standard deviations and quantiles, $\widehat{R}$, the bulk and tail ESS, every MCSE, and the per-chain acceptance rates and means. With snapshots only, it also thins the $V_0$ samples to about one per effective sample and runs the Kolmogorov–Smirnov test against $\mathrm{U}(0,2)$.
- `mcse_mean(x, ess)` is the MCSE of a mean, which we call with the bulk ESS as an approximation (Section 4.3), and `mcse_sd(x)` is the delta-method MCSE of a standard deviation, which uses the ESS of the squared deviations themselves.
- `precond_cov(n, m)` is the fixed proposal covariance $C$, taken from the analysis and never from the grid: $\mathrm{diag}(1/3, 72/n)$ with snapshots only, and the matrix (8) with lifetimes.
- `grid_all(y, n, m, size)` collects the grid summaries, including the external fraction when there are lifetimes, and `main()` loops over the settings, writes `summary.json` and one `samples_n{n}_m{m}.npz` per setting, and prints one line per sampler and setting.

### `check_mcse.py`

This script checks that the Monte Carlo standard errors are calibrated. `check_setting(j, n, m, sampler)` redraws the same 20 data sets (same seed, drawn first) and repeats the sampler `K = 10` times independently on each of them, with seed `2000 + j` for isotropic RWMH and `4000 + j` for the preconditioned sampler. For the means and standard deviations of $V_0$ and $\epsilon$, the spread of the ten estimates is the actual Monte Carlo error, so we compare it with the median reported MCSE and pool $z = (\text{RWMH} - \text{grid})/\text{MCSE}$ over all $10 \times 20$ runs. `CHECK` lists the settings, which are every setting except $n_\tau = 10^4$ for isotropic RWMH, and Experiment 1 and $n_\tau = 10^3$ for the preconditioned sampler. `main()` writes `mcse_check.json`.

### `make_figures.py`

This script makes the four figures and the rows of Tables 2 and 3 from the saved results. `fig_posteriors`, `fig_snapshots_only`, `fig_widths` and `fig_agreement` make Figures 1 to 4, and `tables(S)` writes `tables.tex`, which holds the table rows followed by the output of `text_numbers(S)`, a comment line for every number quoted in Sections 5 and 6 along with what each one pools. The pooling rules are set by `passes` (a data set passes if $\widehat{R} < 1.01$ and every bulk and tail ESS exceeds 400) and by `EXCLUDED`, which leaves $n_\tau = 10^4$ out of every pooled statistic for both samplers. This exclusion was decided after pilot runs showed both samplers failing there (Section 5.4), and within every other setting all 20 data sets are pooled, with the values for the passing data sets alone also given where some fail. The helpers are `settings` (which settings a sampler ran in, and which of them are pooled), `zvals` and `pooled` (the standardized differences against the grid), `predicted_cov` (the same $C$ as `precond_cov`), `zline` (a one-line summary of a set of $z$ values) and `load` (the saved samples of one setting).

### `diagnose.py`

This script reruns two diagnostics behind Sections 5.4 and 5.5 and prints them, without changing any saved result. `tuning(S)` reruns the tuning stage of the preconditioned sampler at $n_\tau = 10^4$ with the same seeds and data, keeps each chain's own tuned step and its position at the end of tuning, checks that the steps match `tune_step` and the saved results, and relates them to the data sets that fail. `pairing()` reruns the preconditioned repeats of `check_mcse.py` at $n_\tau = 10^3$ and reports how the standardized differences of the two coordinates are correlated. `passes` is the same pass rule as in `make_figures.py`.

## Repository Structure

| Path                                     | Contents                                                                                                                                                                                                                                                                                                                                          |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `as17812_MLforIP&DA_final_writeup.pdf` | The report                                                                                                                                                                                                                                                                                                                                        |
| `scripts/`                             | The five scripts described above                                                                                                                                                                                                                                                                                                                  |
| `numerical_results/`                   | The saved results used in the report:`summary.json` (every estimate and diagnostic, per data set), `mcse_check.json` (the repeated runs), `tables.tex` (the table rows and every number quoted in the text), and `samples_n{n}_m{m}.npz` (the grid posterior and every tenth step of four chains, for the first data set of each setting) |
| `figs/`                                | The four figures that appear in the report                                                                                                                                                                                                                                                                                                        |

## Reproducing the Results

All seeds are fixed, so the scripts reproduce every number in the report. From `scripts/`, run in order:

```bash
python run_experiments.py
python check_mcse.py
python make_figures.py
python diagnose.py
```

Note that the scripts read and write `scripts/results/` and `scripts/figures/`, not the top-level folders, so a fresh run leaves the saved copies in `numerical_results/` and `figs/` untouched and can be compared against them.

## Environment

Python 3.13.11 (Anaconda) with NumPy, SciPy and Matplotlib.

## References

E. Bach, R. Baptista, D. Sanz-Alonso, A. M. Stuart. *Machine Learning for Inverse Problems and Data Assimilation*. Lecture notes, Fall 2026 (cf. arXiv:2410.10523).

A. Vehtari, A. Gelman, D. Simpson, B. Carpenter, P.-C. Bürkner. Rank-normalization, folding, and localization: an improved $\widehat{R}$ for assessing convergence of MCMC. *Bayesian Analysis* 16 (2021), 667–718.

## AI Disclosure

Over the course of the past few months, I have consistently used ChatGPT Plus to assist with the development of this project. ChatGPT was particularly helpful in developing the digamma and trigamma calculations, identifying the exact Fisher information interpretation, writing and verifying the computational scripts, and refining the presentation of the manuscript. It also helped me recognize the importance of investigating posterior anisotropy and covariance-preconditioned RWMH, which became a substantial component of the numerical results.

Toward the end of the project, I used ChatGPT and Gemini Neon to obtain additional feedback on the mathematical derivations, experimental methodology, code correctness, reproducibility, and writing. Their feedback helped me identify overly assertive language, limitations in the experimental design, and errors or ambiguities in earlier drafts.

I take responsibility for the final mathematical arguments, modeling decisions, numerical results, and conclusions presented in the report. I also want to acknowledge that AI assistance was instrumental in achieving the scope and depth of this project within a single semester. An ongoing personal goal of mine is to develop the mathematical and computational independence necessary to conduct an investigation of this nature without relying as extensively on these tools.

## Contact:

as17812@nyu.edu
