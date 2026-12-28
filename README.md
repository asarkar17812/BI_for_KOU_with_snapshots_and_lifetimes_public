# Bayesian Inference for Killed Ornstein–Uhlenbeck Processes Given Snapshots and Lifetimes

This is an attempt to tell apart two dangers that can make a simulated population die out, one internal and one external (like a catastrophe). The populations still alive tell you only about the internal one, however many you look at. For the external one you also need to know how long others lasted. With 1,000 still alive, adding 100 lifetimes cut the uncertainty about the external one from 0.58 to 0.12 on average (its true strength is 0.5). The [report (PDF)](as17812_MLforIP%26DA_final_writeup.pdf) has the derivations and the rest of the results.

![Three heat maps of which values fit the simulated data, where the fit gets narrower as lifetimes are added. The external danger, V0, runs from 0 to 2 across and the internal danger, epsilon, from 0 to 5 upward. With 1,000 populations still alive and no lifetimes, the dark area is a level band across the full width, at epsilon of about 1.5. With 10 lifetimes it is a wide oval that fades toward both sides, with the cross for the true values, 0.5 and 1.5, at its lower left. With 100 it is a small tilted oval, with the cross on its right side.](figs/fig_posteriors.png)

Darker means more probable within a panel, and the cross marks the true strengths, $V_0$ for the external danger and $\varepsilon$ for the internal one (also the dashed line). Each panel is a different data set, with 1,000 still alive ($n_x$) and 0, 10 or 100 lifetimes ($n_\tau$). Of the 20 data sets with 10 lifetimes, the middle one leaves $V_0$ the most uncertain.

## Background

This was my final project for Andrew M. Stuart's class Machine Learning for Inverse Problems and Data Assimilation (NYU Courant, fall 2026).

A population could be something like the yeast in an experiment by Dai and others (2012). In this model, the internal danger grows as a population strays from its usual size, while the external one stays the same. A *snapshot* is how far from that size a population is, long after it started, if it's still alive, and one look gives you many. A *lifetime* is how long one lasted, and it costs a full run, so I compared what each is worth.

## The model

$X_t$ is how far a population is from its usual size at time $t$. It's pulled back toward $0$ and shaken at random (the $dB_t$), which makes it an Ornstein–Uhlenbeck process, and dies out (is "killed") at a rate $V$, both dangers added together:

$$
dX_t = -X_t dt + dB_t
$$

$$
\text{killed at rate } V(x) = V_0 + \varepsilon x^2
$$

The populations still alive settle into a normal distribution (called quasi-stationary), and then die out at a constant rate $\Lambda$. Lifetimes are counted from there. I drew the data straight from these formulas, using $V_0 = 0.5$ and $\varepsilon = 1.5$:

$$
\text{snapshots} \sim \mathcal{N}\left(0, \frac{1}{1 + \omega}\right)
$$

$$
\text{lifetimes} \sim \mathrm{Exp}(\Lambda)
$$

$$
\Lambda = V_0 + \frac{\omega - 1}{2} \qquad \omega = \sqrt{1 + 2\varepsilon}
$$

$V_0$ isn't in the formula for snapshots, so they can't show it, and lifetimes alone only give $\Lambda$ ($V_0$ plus the average internal danger). Snapshots give that average through $\varepsilon$, and the rest is $V_0$.

Before any data, I counted every $V_0$ from 0 to 2 and $\varepsilon$ from 0 to 5 as equally probable (the prior). The data narrows that down to the posterior, the shading in the figure. I computed it on a 200 by 200 grid, and used that to check a sampler from the class, random-walk Metropolis–Hastings (RWMH), which takes random steps and spends more time near probable answers.

## Results

The spread is how uncertain $V_0$ is (its posterior standard deviation on the grid), averaged over 20 data sets with 1,000 snapshots each.

| Lifetimes | Spread | Predicted |
|---:|---:|---:|
| 0 | 0.577 | 0.577 (prior) |
| 10 | 0.313 | 0.323 |
| 100 | 0.117 | 0.120 |
| 1,000 | 0.075 | 0.074 |
| 10,000 | 0.068 | 0.068 |

For these true values, the predicted square of the spread is about

$$
\frac{1}{n_\tau} + \frac{4.5}{n_x}
$$

More lifetimes only shrink the first part. With 1,000 snapshots the two parts are equal at about 220 lifetimes, where the spread is about 0.095. Even unlimited lifetimes would only bring it to 0.067 unless you add snapshots too.

Plain (isotropic) RWMH matched the grid within random error up to 1,000 lifetimes. With 1,000 it was slow, because the probable answers form a long, thin shape, and stretching its steps to match (preconditioning) made one run do the work of about ten. I set that up with the true values, which nobody has in practice.

## Limitations

- Everything is simulated, with one pair of true values.
- I took the strength of the pull and shaking as known. Without that, even both kinds of data together couldn't tell the two dangers apart.
- Real populations near a tipping point collapse by shrinking, but here growing is just as dangerous.
- With 10,000 lifetimes, neither version of RWMH converged reliably in 20,000 steps per chain. The plain one passed the checks in 0 of 20 data sets (18 with 1,000 lifetimes) and the stretched one in 13.

## Running it

I used Python 3.13.11 (Anaconda). From the top folder of this repository, in this order:

```bash
pip install numpy scipy matplotlib
cd scripts
python run_experiments.py   # about a minute
python check_mcse.py        # a little under two minutes
python make_figures.py      # a few seconds
python diagnose.py          # about 10 seconds
```

New results go to `scripts/results/` and `scripts/figures/`, so the saved ones stay as they are. The seeds are fixed, so `scripts/results/tables.tex` should match `numerical_results/tables.tex`, apart from the last digits of a few effective sample sizes [because of how ties are ordered](scripts/README.md#tied-ranks).

## What is in the repository

| Path | Contents |
|---|---|
| [Report (PDF)](as17812_MLforIP%26DA_final_writeup.pdf) | The report I submitted |
| [`scripts/`](scripts/README.md) | The five scripts, function by function |
| `numerical_results/` | The saved results |
| `figs/` | The report's four figures, plus the PNG above |

## References

E. Bach, R. Baptista, D. Sanz-Alonso, A. M. Stuart. *Machine Learning for Inverse Problems and Data Assimilation*. Lecture notes, Fall 2026 (cf. [arXiv:2410.10523](https://arxiv.org/abs/2410.10523)).

B. Chen. [Course notebooks](https://github.com/wispcarey/ML_for_IP_and_DA), folder `Demos`. The grid and RWMH follow these.

L. Dai, D. Vorselen, K. S. Korolev, J. Gore. Generic indicators for loss of resilience before a tipping point leading to population collapse. *Science* 336 (2012), 1175–1177.

A. Vehtari, A. Gelman, D. Simpson, B. Carpenter, P.-C. Bürkner. Rank-normalization, folding, and localization: an improved $\widehat{R}$ for assessing convergence of MCMC. *Bayesian Analysis* 16 (2021), 667–718. The convergence checks come from here.

## AI Disclosure

Over the course of the past few months, I have consistently used ChatGPT Plus to assist with the development of this project. ChatGPT was particularly helpful in developing the digamma and trigamma calculations, identifying the exact Fisher information interpretation, writing and verifying the computational scripts, and refining the presentation of the manuscript. It also helped me recognize the importance of investigating posterior anisotropy and covariance-preconditioned RWMH, which became a substantial component of the numerical results.

Toward the end of the project, I used ChatGPT and Gemini Neon to obtain additional feedback on the mathematical derivations, experimental methodology, code correctness, reproducibility, and writing. Their feedback helped me identify overly assertive language, limitations in the experimental design, and errors or ambiguities in earlier drafts.

I take responsibility for the final mathematical arguments, modeling decisions, numerical results, and conclusions presented in the report. I also want to acknowledge that AI assistance was instrumental in achieving the scope and depth of this project within a single semester. An ongoing personal goal of mine is to develop the mathematical and computational independence necessary to conduct an investigation of this nature without relying as extensively on these tools.

## Contact

ayush.sarkar@nyu.edu
