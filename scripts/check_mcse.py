import json
import numpy as np
import ou_inverse as M
import run_experiments as R

K = 10
CHECK = {"rwmh": (0, 1, 2, 3, 4, 5, 6, 7), "pre": (0, 1, 2, 7)}     # setting indices
SEED = {"rwmh": 2000, "pre": 4000}

def check_setting(j, n, m, sampler):
    """Repeats a sampler K times on each data set of setting j and compares the spread of the estimates with the MCSEs."""
    rng = np.random.default_rng(1000 + j)
    ys = np.array([M.simulate(R.U_TRUE, n, m, rng) for _ in range(R.N_DATA)])     # the same data sets
    grid = [M.grid_summary(*M.grid_posterior(y, n, m))[0] for y in ys]
    chol = np.linalg.cholesky(R.precond_cov(n, m)) if sampler == "pre" else None
    Y = np.repeat(ys, K * R.N_CHAINS, axis=0)
    post, _, _ = R.sample(Y, n, m, np.random.default_rng(SEED[sampler] + j), chol=chol)

    est = np.zeros((R.N_DATA, K, 4))
    mcse = np.zeros_like(est)
    for d in range(R.N_DATA):
        for k in range(K):
            cs = slice((d * K + k) * R.N_CHAINS, (d * K + k + 1) * R.N_CHAINS)
            for i in range(2):
                x = post[:, cs, i]
                flat = x.ravel()
                est[d, k, 2 * i:2 * i + 2] = flat.mean(), flat.std()
                mcse[d, k, 2 * i:2 * i + 2] = R.mcse_mean(flat, M.ess_bulk(x)), R.mcse_sd(x)
    exact = np.array([[g[p][s] for p in ("V0", "eps") for s in ("mean", "sd")] for g in grid])
    z = (est - exact[:, None, :]) / mcse
    ratio = est.std(axis=1, ddof=1) / np.median(mcse, axis=1)                   # (data sets, quantities)
    names = ["V0_mean", "V0_sd", "eps_mean", "eps_sd"]
    return dict(n=n, m=m, K=K,
                ratio_median={q: float(np.median(ratio[:, i])) for i, q in enumerate(names)},
                frac_outside_2=float(np.mean(np.abs(z) > 2)), n_z=int(z.size))

def main():
    out = {}
    for sampler, idx in CHECK.items():
        out[sampler] = {}
        for j in idx:
            n, m = R.SETTINGS[j]
            out[sampler][f"n{n}_m{m}"] = r = check_setting(j, n, m, sampler)
            print(f"{sampler:>4} n={n:>5} m={m:>5}  spread/MCSE "
                  + " ".join(f"{q} {v:.2f}" for q, v in r["ratio_median"].items())
                  + f"  |z|>2: {r['frac_outside_2']:.3f} of {r['n_z']}")
    (R.OUT / "mcse_check.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()