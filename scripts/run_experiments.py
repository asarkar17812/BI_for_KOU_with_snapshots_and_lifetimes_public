"""Runs both experiments and saves the per-data-set summaries and samples to results/.  The Scripts section
of the README describes each function."""
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kstest

import ou_inverse as M

U_TRUE = (0.5, 1.5)
SETTINGS = [(100, 0), (1000, 0), (10000, 0), (1000, 10), (1000, 30), (1000, 100),
            (1000, 300), (1000, 1000), (1000, 10000)]
PRECOND = (0, 1, 2, 7, 8)                       # indices of the settings that also get the preconditioned sampler
FINEST = {(1000, 10000): 800}                   # an extra grid check where the posterior is narrowest
N_DATA, N_CHAINS, N_STEPS, BURN = 20, 4, 20000, 2000
PROBS = (0.05, 0.5, 0.95)
OUT = Path(__file__).resolve().parent / "results"


def mcse_mean(x, ess):
    """MCSE std(x) / sqrt(ess) of the mean of the draws x.

    We call it with the bulk (rank-normalized) ESS as an approximation to the ESS of the mean (report,
    Section 4.3), and check_mcse.py tests the resulting MCSEs against repeated runs.
    """
    return float(np.std(x) / np.sqrt(ess))


def mcse_sd(x):
    """Delta-method MCSE of the standard deviation of chains x (N, M), from the squared deviations.

    Note that the ESS is that of the squared deviations themselves, since along a direction the data cannot see
    they decorrelate faster than x, so the bulk ESS of x would overstate the error (check_mcse.py).
    """
    d2 = (x - x.mean()) ** 2
    return float(np.std(d2) / (2.0 * np.std(x) * np.sqrt(M.ess_basic(d2))))


def precond_cov(n, m):
    """Fixed proposal covariance C of the preconditioned sampler, taken from the analysis and never from the grid.

    With m = 0 it is diag(1/3, 72/n), the exact variance of V0 (Proposition 2.1) and the prediction (8) for eps,
    and with m > 0 it is the linear-Gaussian covariance (8), A^{-1} diag(2/n, 1/m) A^{-T} at u_true.
    """
    if m == 0:
        return np.diag([1.0 / 3.0, 72.0 / n])
    return np.array([[1.0 / m + 4.5 / n, -18.0 / n], [-18.0 / n, 72.0 / n]])


def sample(Y, n, m, rng, chol=None):
    """Tunes, then runs RWMH for every row of Y (one chain each), with the step averaged over each data set's chains."""
    step = M.tune_step(Y, n, m, rng, chol=chol)
    step = np.repeat(step.reshape(-1, N_CHAINS).mean(axis=1), N_CHAINS)
    u0 = np.column_stack([rng.uniform(0, M.V0_MAX, len(Y)), rng.uniform(0, M.EPS_MAX, len(Y))])
    chains, acc = M.rwmh(Y, n, m, u0, step, N_STEPS, rng, chol=chol)
    return chains[BURN + 1:], step, acc                             # (N_STEPS - BURN, C, 2)


def summarize(post, cs, step, acc, m):
    """Estimates and diagnostics for the chains cs of one data set."""
    r = dict(step=float(step[cs][0]), acceptance=float(acc[cs].mean()))
    # per-chain acceptance and means, to describe a failure to converge
    r["chains"] = dict(acceptance=acc[cs].tolist(), V0_mean=post[:, cs, 0].mean(axis=0).tolist(),
                       eps_mean=post[:, cs, 1].mean(axis=0).tolist())
    for j, name in enumerate(["V0", "eps"]):
        x = post[:, cs, j]
        flat = x.ravel()
        eb, et = M.ess_bulk(x), M.ess_tail(x)
        q = np.quantile(flat, PROBS)
        r[name] = dict(mean=float(flat.mean()), sd=float(flat.std()), q05=float(q[0]), q50=float(q[1]),
                       q95=float(q[2]), rhat=M.rhat(x), ess_bulk=eb, ess_tail=et,
                       mcse_mean=mcse_mean(flat, eb), mcse_sd=mcse_sd(x))
        for p, s in zip(PROBS, ("q05", "q50", "q95")):
            r[name][f"mcse_{s}"] = M.mcse_quantile(x, p)
    if m == 0:
        # thin the pooled V0 draws to about one draw per effective sample, then test against U(0, 2)
        x = post[:, cs, 0]
        thin = max(1, int(round(x.size / r["V0"]["ess_bulk"])))
        sample_ = x[::thin].ravel()
        ks = kstest(sample_, "uniform", args=(0.0, M.V0_MAX))
        r["V0"]["ks_stat"], r["V0"]["ks_p"], r["V0"]["ks_size"] = float(ks.statistic), float(ks.pvalue), int(sample_.size)
    return r


def grid_all(y, n, m, size=200):
    """Grid summaries of one data set, with the external fraction when there are lifetimes."""
    v, e, p = M.grid_posterior(y, n, m, size, size)
    g, pv, pe = M.grid_summary(v, e, p)
    if m > 0:
        g["frac"] = M.grid_external_fraction(v, e, p)
    return g, (v, e, p, pv, pe)


def run_setting(j, n, m):
    """Grid posteriors and both samplers for the 20 data sets of setting j (seeds as in Table 4)."""
    rng = np.random.default_rng(1000 + j)
    ys = np.array([M.simulate(U_TRUE, n, m, rng) for _ in range(N_DATA)])
    rows, keep = [], {}
    for d, y in enumerate(ys):
        g, (v, e, p, pv, pe) = grid_all(y, n, m)
        row = dict(data=d, y=y.tolist(), grid=g, grid_fine=grid_all(y, n, m, 400)[0])
        if (n, m) in FINEST:
            row[f"grid_{FINEST[n, m]}"] = grid_all(y, n, m, FINEST[n, m])[0]
        rows.append(row)
        if d == 0:
            keep.update(v=v, e=e, p=p, pv=pv, pe=pe)

    # all chains of all data sets at once: chain c belongs to data set c // N_CHAINS
    Y = np.repeat(ys, N_CHAINS, axis=0)
    post, step, acc = sample(Y, n, m, rng)
    for d, row in enumerate(rows):
        row["rwmh"] = summarize(post, slice(d * N_CHAINS, (d + 1) * N_CHAINS), step, acc, m)
    keep.update(chains=post[::10, :N_CHAINS], y0=ys[0])

    if j in PRECOND:
        # the same data sets, new chains: proposal N(u, beta C) with the analytic C
        post, step, acc = sample(Y, n, m, np.random.default_rng(3000 + j), chol=np.linalg.cholesky(precond_cov(n, m)))
        for d, row in enumerate(rows):
            row["pre"] = summarize(post, slice(d * N_CHAINS, (d + 1) * N_CHAINS), step, acc, m)
    return rows, keep


def main():
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    summary = {}
    for j, (n, m) in enumerate(SETTINGS):
        rows, keep = run_setting(j, n, m)
        summary[f"n{n}_m{m}"] = dict(n=n, m=m, rows=rows)
        np.savez_compressed(OUT / f"samples_n{n}_m{m}.npz", **keep)
        for key in ("rwmh", "pre"):
            if key not in rows[0]:
                continue
            r = [row[key] for row in rows]
            print(f"n={n:>5} m={m:>5} {key:>4}  acc={np.mean([x['acceptance'] for x in r]):.2f}  "
                  f"max rhat={max(max(x['V0']['rhat'], x['eps']['rhat']) for x in r):.4f}  "
                  f"min ess={min(min(x['V0']['ess_bulk'], x['eps']['ess_bulk']) for x in r):.0f}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"total time {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
