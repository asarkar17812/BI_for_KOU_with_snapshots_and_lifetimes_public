import json
import numpy as np
import check_mcse as CM
import ou_inverse as M
import run_experiments as R

def passes(x):
    return (max(x["V0"]["rhat"], x["eps"]["rhat"]) < 1.01
            and min(x[p][e] for p in ("V0", "eps") for e in ("ess_bulk", "ess_tail")) > 400)

def tuning(S, j=8):
    """Reruns the preconditioned tuning at n_tau = 1e4 and relates each chain's tuned step to the failing data sets."""
    n, m = R.SETTINGS[j]
    rng = np.random.default_rng(1000 + j)
    ys = np.array([M.simulate(R.U_TRUE, n, m, rng) for _ in range(R.N_DATA)])
    Y = np.repeat(ys, R.N_CHAINS, axis=0)
    chol = np.linalg.cholesky(R.precond_cov(n, m))
    rng = np.random.default_rng(3000 + j)
    # the loop of M.tune_step, with the same draws in the same order, keeping the final positions
    C = Y.shape[0]
    u = np.column_stack([rng.uniform(0, M.V0_MAX, C), rng.uniform(0, M.EPS_MAX, C)])
    lam0 = M.decay_rate(u[:, 0], u[:, 1])
    lp = M.log_posterior(u, Y, n, m)
    log_step = np.full(C, np.log(0.5))
    for t in range(2000):
        v = u + np.exp(log_step)[:, None] * M._noise(rng, C, chol)
        lpv = M.log_posterior(v, Y, n, m)
        alpha = np.exp(np.minimum(0.0, lpv - lp))
        accept = rng.uniform(size=C) < alpha
        u = np.where(accept[:, None], v, u)
        lp = np.where(accept, lpv, lp)
        log_step += (alpha - 0.3) / np.sqrt(t + 1.0)
    step = np.exp(log_step)
    assert np.allclose(step, M.tune_step(Y, n, m, np.random.default_rng(3000 + j), chol=chol))
    avg = step.reshape(R.N_DATA, R.N_CHAINS).mean(axis=1)
    rows = S[f"n{n}_m{m}"]["rows"]
    assert np.allclose(avg, [r["pre"]["step"] for r in rows])
    edge = u[:, 1] > 4.5
    fail = sorted(r["data"] for r in rows if not passes(r["pre"]))
    smallest = sorted(np.argsort(avg)[:len(fail)].tolist())
    print(f"n_tau = {m}, preconditioned tuning: {edge.sum()} of {C} chains end at eps > 4.5; "
          f"their starting Lambda_u in [{lam0[edge].min():.2f}, {lam0[edge].max():.2f}]")
    print(f"  tuned step, median: chains ending at eps > 4.5 {np.median(step[edge]):.3f}, others {np.median(step[~edge]):.2f}")
    print(f"  averaged step per data set in [{avg.min():.3f}, {avg.max():.2f}]; failing data sets {fail}; "
          f"the {len(fail)} smallest averaged steps {smallest}; same: {fail == smallest}")

def pairing(j=7):
    """Reruns the preconditioned repeats at n_tau = 1e3 and reports how the z of the two coordinates are correlated."""
    n, m = R.SETTINGS[j]
    rng = np.random.default_rng(1000 + j)
    ys = np.array([M.simulate(R.U_TRUE, n, m, rng) for _ in range(R.N_DATA)])
    grid = [M.grid_summary(*M.grid_posterior(y, n, m))[0] for y in ys]
    Y = np.repeat(ys, CM.K * R.N_CHAINS, axis=0)
    post, _, _ = R.sample(Y, n, m, np.random.default_rng(CM.SEED["pre"] + j),
                          chol=np.linalg.cholesky(R.precond_cov(n, m)))
    z = []
    for d in range(R.N_DATA):
        for k in range(CM.K):
            cs = slice((d * CM.K + k) * R.N_CHAINS, (d * CM.K + k + 1) * R.N_CHAINS)
            row = []
            for p in ("V0", "eps"):
                x = post[:, cs, 0 if p == "V0" else 1]
                flat = x.ravel()
                row += [(flat.mean() - grid[d][p]["mean"]) / R.mcse_mean(flat, M.ess_bulk(x)),
                        (flat.std() - grid[d][p]["sd"]) / R.mcse_sd(x)]
            z.append(row)
    z = np.array(z)                              # columns: V0 mean, V0 sd, eps mean, eps sd
    out = np.abs(z) > 2
    print(f"n_tau = {m}, preconditioned repeats: |z| > 2 in {out.mean():.4f} of {z.size} values, largest |z| {np.abs(z).max():.2f}")
    print(f"  correlation of z: means {np.corrcoef(z[:, 0], z[:, 2])[0, 1]:+.2f}, standard deviations {np.corrcoef(z[:, 1], z[:, 3])[0, 1]:+.2f}")
    print(f"  runs with |z| > 2 for the mean of V0: {out[:, 0].sum()}, of which also for the mean of eps: {(out[:, 0] & out[:, 2]).sum()}; "
          f"for the sd of V0: {out[:, 1].sum()}, of which also for the sd of eps: {(out[:, 1] & out[:, 3]).sum()}")

if __name__ == "__main__":
    S = json.loads((R.OUT / "summary.json").read_text())
    tuning(S)
    pairing()