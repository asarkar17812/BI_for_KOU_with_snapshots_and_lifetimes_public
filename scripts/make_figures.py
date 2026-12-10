import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.stats import binom, gamma, norm

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
U_TRUE = (0.5, 1.5)
BLUE, DARK, GREY, ORANGE = "#3465a4", "#1b2a3a", "#8a8a8a", "#c46a1f"
EXP1 = ("n100_m0", "n1000_m0", "n10000_m0")
LIFETIMES = (10, 30, 100, 300, 1000, 10000)
EXCLUDED = {"rwmh": {"n1000_m10000"}, "pre": {"n1000_m10000"}}
MOMENTS, QUANTILES = ("mean", "sd"), ("q05", "q50", "q95")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "font.family": "serif",
                     "mathtext.fontset": "cm"})

def load(n, m):
    return np.load(RES / f"samples_n{n}_m{m}.npz")

def predicted_cov(n, m):
    """The linear-Gaussian covariance (8), or without lifetimes the exact variance of V0 and (8) for eps."""
    if m == 0:
        return np.diag([1 / 3, 72 / n])
    return np.array([[1 / m + 4.5 / n, -18 / n], [-18 / n, 72 / n]])

def passes(x):
    return (max(x["V0"]["rhat"], x["eps"]["rhat"]) < 1.01
            and min(x[p][e] for p in ("V0", "eps") for e in ("ess_bulk", "ess_tail")) > 400)

def settings(S, key):
    """Settings in which sampler `key` ran, and those of them that enter pooled statistics."""
    ran = [k for k, b in S.items() if key in b["rows"][0]]
    return ran, [k for k in ran if k not in EXCLUDED[key]]

def zvals(rows, key, stats, only_passing=False):
    """(RWMH - grid) / MCSE for V0 and eps and the given statistics, with one row per data set."""
    rows = [r for r in rows if passes(r[key])] if only_passing else rows
    return np.array([[(r[key][p][s] - r["grid"][p][s]) / r[key][p][f"mcse_{s}"]
                      for p in ("V0", "eps") for s in stats] for r in rows])

def pooled(S, keys, key, stats, only_passing=False):
    return np.concatenate([zvals(S[k]["rows"], key, stats, only_passing).ravel() for k in keys])

def fig_posteriors():
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
    for ax, m in zip(axes, (0, 10, 100)):
        s = load(1000, m)
        p = s["p"] / s["p"].max()
        ax.pcolormesh(s["v"], s["e"], p.T, cmap="Blues", vmin=0, vmax=1, shading="auto", rasterized=True)
        ax.plot(*U_TRUE, "x", color=DARK, ms=6, mew=1.5)
        ax.axhline(U_TRUE[1], color=GREY, lw=0.7, ls="--")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 5)
        ax.set_xlabel(r"$V_0$")
        ax.set_title(rf"$n_x=10^3$, $n_\tau={m}$")
    axes[0].set_ylabel(r"$\varepsilon$")
    fig.tight_layout()
    fig.savefig(FIG / "fig_posteriors.pdf")
    plt.close(fig)

def fig_snapshots_only():
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.6))
    for j, n in enumerate((100, 1000, 10000)):
        s = load(n, 0)
        ch = s["chains"]                                   # (T, 4, 2), every 10th step after burn-in
        ax = axes[0, j]
        ax.hist(ch[:, :, 0].ravel(), bins=40, range=(0, 2), density=True, color=BLUE, alpha=0.75)
        ax.axhline(0.5, color=DARK, lw=1.2, label=r"Exact $\mathrm{U}(0,2)$")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 0.9)
        ax.set_title(rf"$n_x=10^{int(np.log10(n))}$, $n_\tau=0$")
        ax.set_xlabel(r"$V_0$")
        ax = axes[1, j]
        t = np.arange(ch.shape[0]) * 10
        ax.plot(t[:600], ch[:600, 0, 0], color=BLUE, lw=0.6)
        ax.set_ylim(0, 2)
        ax.set_xlabel("Step After Burn-In")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel(r"$V_0$ (One Chain)")
    axes[0, 0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_snapshots_only.pdf")
    plt.close(fig)

def fig_widths(S):
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for k, m in enumerate(LIFETIMES):
        key = f"n1000_m{m}"
        rows = S[key]["rows"]
        g = np.array([r["grid"]["V0"]["sd"] for r in rows])
        jitter = m * np.exp(np.linspace(-0.08, 0.08, len(g)))
        ax.plot(jitter, g, "o", color=BLUE, ms=2.5, alpha=0.6, label="Grid, Each Data Set" if k == 0 else None)
        ax.plot(m, g.mean(), "s", color=DARK, ms=5, label="Grid, Average" if k == 0 else None)
        if key not in EXCLUDED["rwmh"]:                 # no RWMH marker where RWMH did not converge
            h = np.array([r["rwmh"]["V0"]["sd"] for r in rows])
            ax.plot(m * 1.25, h.mean(), "D", color=ORANGE, ms=4, label="RWMH, Average" if k == 0 else None)
    mm = np.geomspace(6, 16000, 200)
    ax.plot(mm, np.sqrt(1 / mm + 4.5 / 1000), color=DARK, lw=1, label=r"$(1/n_\tau+4.5/n_x)^{1/2}$")
    ax.plot(mm, np.sqrt(1 / mm), color=GREY, lw=0.8, ls="--", label=r"$n_\tau^{-1/2}$")
    ax.axhline(np.sqrt(4.5 / 1000), color=GREY, lw=0.8, ls=":", label=r"$(4.5/n_x)^{1/2}$")
    ax.axvline(1000 / 4.5, color=GREY, lw=0.6, ls="-.", label=r"$n_\tau=n_x/4.5$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 16000)
    ax.set_ylim(0.055, 0.45)
    ax.set_xlabel(r"Number of Lifetimes $n_\tau$ ($n_x=10^3$)")
    ax.set_ylabel(r"$\Sigma_{11}^{1/2}$")
    ax.set_yticks([0.06, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticklabels(["0.06", "0.1", "0.2", "0.3", "0.4"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(LIFETIMES)
    ax.set_xticklabels(["10", "30", "100", "300", "1000", r"$10^4$"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "fig_widths.pdf")
    plt.close(fig)

def fig_agreement(S):
    _, keys = settings(S, "rwmh")
    zm, zq = pooled(S, keys, "rwmh", MOMENTS), pooled(S, keys, "rwmh", QUANTILES)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    t = np.linspace(-4, 4, 200)
    for ax, z, title in zip(axes, (zm, zq), (rf"Means and Standard Deviations ({zm.size} Values)",
                                             rf"5%, 50% and 95% Quantiles ({zq.size} Values)")):
        ax.hist(z, bins=32, range=(-4, 4), density=True, color=BLUE, alpha=0.75, label="RWMH Minus Grid, in MCSE")
        ax.plot(t, norm.pdf(t), color=DARK, lw=1.2, label=r"$\mathcal{N}(0,1)$")
        ax.set_title(title)
        ax.set_xlabel("Standardized Difference")
        ax.set_xlim(-4, 4)
    axes[0].set_ylabel("Density")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_agreement.pdf")
    plt.close(fig)

def tables(S):
    lines = ["% Table 3: snapshots only (isotropic RWMH, then preconditioned ESS of V0 and eps)"]
    for n in (100, 1000, 10000):
        rows = S[f"n{n}_m0"]["rows"]
        h = lambda p, s, key="rwmh": np.array([r[key][p][s] for r in rows])
        g = lambda p, s: np.array([r["grid"][p][s] for r in rows])
        step = np.mean([r["rwmh"]["step"] for r in rows])
        acc = np.mean([r["rwmh"]["acceptance"] for r in rows])
        ks = h("V0", "ks_p")
        lines.append(f"$10^{int(np.log10(n))}$ & {step:.2f} & {acc:.2f} & {h('V0','mean').mean():.3f} & "
                     f"{np.abs(h('V0','mean')-1).max():.3f} & {h('V0','sd').mean():.3f} & {np.median(ks):.2f} & "
                     f"{(ks < 0.05).sum()} & {np.median(h('V0','ess_bulk')):.0f} & {np.median(h('eps','ess_bulk')):.0f} & "
                     f"{np.median(h('V0','ess_bulk','pre')):.0f} & {np.median(h('eps','ess_bulk','pre')):.0f} & "
                     f"{g('eps','sd').mean():.3f} & {np.sqrt(72/n):.3f} \\\\")
    lines.append("% Table 4: lifetimes added (isotropic RWMH; * = not converged, estimates not shown)")
    for m in LIFETIMES:
        key = f"n1000_m{m}"
        rows = S[key]["rows"]
        h = lambda p, s: np.array([r["rwmh"][p][s] for r in rows])
        g = lambda p, s: np.array([r["grid"][p][s] for r in rows])
        C = predicted_cov(1000, m)
        bad = key in EXCLUDED["rwmh"]
        flag = r"$^\ast$" if bad else ""
        rh = max(max(r["rwmh"]["V0"]["rhat"], r["rwmh"]["eps"]["rhat"]) for r in rows)
        lab = r"$10^4$" if m == 10000 else str(m)
        # grid: m1, sd (average, range), eps sd, rho | prediction (8): sd, rho | isotropic RWMH: sd, ESS, R-hat, pass
        lines.append(f"{lab} & {g('V0','mean').mean():.3f} & {g('V0','sd').mean():.3f} & "
                     f"[{g('V0','sd').min():.3f}, {g('V0','sd').max():.3f}] & {g('eps','sd').mean():.3f} & "
                     f"{np.mean([r['grid']['corr'] for r in rows]):.3f} & {np.sqrt(C[0, 0]):.3f} & "
                     f"{C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]):.3f} & "
                     + ("--" if bad else f"{h('V0','sd').mean():.3f}")
                     + f" & {np.median(h('V0','ess_bulk')):.0f}{flag} & {rh:.3f}{flag} & {sum(passes(r['rwmh']) for r in rows)} \\\\")
    lines.extend(text_numbers(S))
    (RES / "tables.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

def zline(z):
    return (f"{z.size} values, |z|>2: {np.sum(np.abs(z) > 2)} ({np.mean(np.abs(z) > 2):.3f}), "
            f"in [-2,2] {np.mean(np.abs(z) <= 2):.3f}, in [-3,3] {np.mean(np.abs(z) <= 3):.3f}, "
            f"mean {z.mean():.3f}, sd {z.std():.3f}, max |z| {np.abs(z).max():.2f}")

def text_numbers(S):
    """Numbers quoted in the text of Sections 5 and 6, as comment lines, along with what each one pools."""
    out = ["% ---- convergence: data sets passing R-hat < 1.01 and bulk and tail ESS > 400, per setting"]
    for key in ("rwmh", "pre"):
        ran, _ = settings(S, key)
        for k in ran:
            R = [r[key] for r in S[k]["rows"]]
            rh = np.array([max(x["V0"]["rhat"], x["eps"]["rhat"]) for x in R])
            eb = np.array([min(x["V0"]["ess_bulk"], x["eps"]["ess_bulk"]) for x in R])
            et = np.array([min(x["V0"]["ess_tail"], x["eps"]["ess_tail"]) for x in R])
            ev, ee = (np.array([x[p]["ess_bulk"] for x in R]) for p in ("V0", "eps"))
            acc = np.array([x["acceptance"] for x in R])
            step = np.array([x["step"] for x in R])
            out.append(f"% {key} {k}: pass {sum(passes(x) for x in R)}/20; R-hat >= 1.01 in {np.sum(rh >= 1.01)}, "
                       f"R-hat in [{rh.min():.4f}, {rh.max():.4f}]; min bulk ESS {eb.min():.0f}, min tail ESS {et.min():.0f}; "
                       f"median bulk ESS V0 {np.median(ev):.0f}, eps {np.median(ee):.0f}, median of min {np.median(eb):.0f}; "
                       f"acceptance mean {acc.mean():.2f} range [{acc.min():.2f}, {acc.max():.2f}]; step mean {step.mean():.2f} range [{step.min():.3f}, {step.max():.3f}]")
    for key in ("rwmh", "pre"):
        _, conv = settings(S, key)
        for grp, ks in (("Exp 1", [k for k in conv if k in EXP1]), ("Exp 2", [k for k in conv if k not in EXP1])):
            if not ks:
                continue
            R = [r[key] for k in ks for r in S[k]["rows"]]
            out.append(f"% {key} {grp} converged settings {ks}: max R-hat {max(max(x['V0']['rhat'], x['eps']['rhat']) for x in R):.4f}, "
                       f"min bulk ESS {min(min(x['V0']['ess_bulk'], x['eps']['ess_bulk']) for x in R):.0f}, "
                       f"min tail ESS {min(min(x['V0']['ess_tail'], x['eps']['ess_tail']) for x in R):.0f}")
    r6 = [r["rwmh"] for k in list(S)[:7] for r in S[k]["rows"]]
    out.append(f"% rwmh, settings up to n_tau = 300 (140 data sets): max R-hat {max(max(x['V0']['rhat'], x['eps']['rhat']) for x in r6):.4f}, "
               f"min bulk ESS {min(min(x['V0']['ess_bulk'], x['eps']['ess_bulk']) for x in r6):.0f}, "
               f"min tail ESS {min(min(x['V0']['ess_tail'], x['eps']['ess_tail']) for x in r6):.0f}")
    for key in ("rwmh", "pre"):
        k = "n1000_m10000"
        R = [r[key] for r in S[k]["rows"]]
        ca = np.concatenate([x["chains"]["acceptance"] for x in R])
        edge = [(r["data"], i) for r in S[k]["rows"] for i, e in enumerate(r[key]["chains"]["eps_mean"]) if e > 4.9]
        out.append(f"% {key} {k} (not converged): per-chain acceptance in [{ca.min():.2f}, {ca.max():.2f}], "
                   f"{np.sum(ca > 0.5)} of {ca.size} chains above 0.5; chains with mean eps > 4.9: {edge}")
    out.append("% pre n1000_m10000 data sets failing: " + ", ".join(
        f"d{r['data']} (R-hat {max(r['pre']['V0']['rhat'], r['pre']['eps']['rhat']):.3f}, "
        f"min ESS {min(r['pre'][p][e] for p in ('V0', 'eps') for e in ('ess_bulk', 'ess_tail')):.0f}, step {r['pre']['step']:.3f})"
        for r in S["n1000_m10000"]["rows"] if not passes(r["pre"])))

    out.append("% ---- grid accuracy (200 x 200 against 400 x 400, all 9 settings; against 800 x 800 at n_tau = 1e4)")
    allrows = [r for b in S.values() for r in b["rows"]]
    d = lambda a, b, stats: max(abs(r[a][p][s] - r[b][p][s]) for r in allrows if b in r for p in ("V0", "eps") for s in stats)
    dc = lambda a, b: max(abs(r[a]["corr"] - r[b]["corr"]) for r in allrows if b in r)
    df = lambda a, b: max(abs(r[a]["frac"][q] - r[b]["frac"][q]) for r in allrows if b in r and "frac" in r[a] for q in QUANTILES)
    out.append(f"% 200 vs 400: moments {d('grid', 'grid_fine', MOMENTS):.2e}, quantiles {d('grid', 'grid_fine', QUANTILES):.2e}, "
               f"corr {dc('grid', 'grid_fine'):.2e}, V0/Lambda quantiles {df('grid', 'grid_fine'):.2e}")
    out.append(f"% 200 vs 800 (n_tau = 1e4): moments {d('grid', 'grid_800', MOMENTS):.2e}, quantiles {d('grid', 'grid_800', QUANTILES):.2e}, "
               f"corr {dc('grid', 'grid_800'):.2e}, V0/Lambda quantiles {df('grid', 'grid_800'):.2e}")
    for k in ("n1000_m300", "n1000_m1000", "n1000_m10000"):
        rr = S[k]["rows"]
        out.append(f"%   {k} 200 vs 400: moments {max(abs(r['grid'][p][s] - r['grid_fine'][p][s]) for r in rr for p in ('V0', 'eps') for s in MOMENTS):.1e}, "
                   f"quantiles {max(abs(r['grid'][p][s] - r['grid_fine'][p][s]) for r in rr for p in ('V0', 'eps') for s in QUANTILES):.1e}")
    mc, qrat = [], []
    for key in ("rwmh", "pre"):
        _, conv = settings(S, key)
        for k in conv:
            for r in S[k]["rows"]:
                for p in ("V0", "eps"):
                    mc += [(r[key][p][f"mcse_{s}"], key, k, p, s) for s in MOMENTS]
                    qrat += [(abs(r["grid"][p][s] - r["grid_fine"][p][s]) / r[key][p][f"mcse_{s}"], key, k, p, s) for s in QUANTILES]
    mc.sort()
    gm = d("grid", "grid_fine", MOMENTS)
    out.append(f"% smallest moment MCSE over converged runs (both samplers): {mc[0][0]:.2e} {mc[0][1:]}; "
               f"ratio to the largest 200-vs-400 moment change {mc[0][0] / gm:.1f}")
    out.append(f"% 200-vs-400 quantile change / quantile MCSE over converged runs: max {max(qrat)[0]:.2f} {max(qrat)[1:]}, "
               f"median {np.median([q[0] for q in qrat]):.3f}")

    out.append("% ---- Experiment 1")
    for n in (100, 1000, 10000):
        rows = S[f"n{n}_m0"]["rows"]
        sd = np.array([r["rwmh"]["V0"]["sd"] for r in rows])
        mcs = np.array([r["rwmh"]["V0"]["mcse_sd"] for r in rows])
        g = np.mean([r["grid"]["eps"]["sd"] for r in rows])
        pa = np.mean([r["pre"]["acceptance"] for r in rows])
        out.append(f"% Exp 1, n={n}: RWMH sd of V0 per data set in [{sd.min():.3f}, {sd.max():.3f}], "
                   f"MCSE in [{mcs.min():.4f}, {mcs.max():.4f}]; grid eps sd / (72/n)^1/2 = {g / np.sqrt(72 / n):.3f}; "
                   f"pre acceptance {pa:.2f}")
    for key in ("rwmh", "pre"):
        z = pooled(S, EXP1, key, MOMENTS)
        out.append(f"% {key} Exp 1 moment z (60 data sets): {zline(z)}")

    out.append("% ---- Experiment 2 (grid, all 20 data sets per setting)")
    for m in LIFETIMES:
        rows = S[f"n1000_m{m}"]["rows"]
        sd = np.array([r["grid"]["V0"]["sd"] for r in rows])
        m1 = np.array([r["grid"]["V0"]["mean"] for r in rows])
        pred = np.sqrt(1 / m + 4.5 / 1000)
        out.append(f"% n_tau={m}: grid sd V0 mean {sd.mean():.4f} (se {sd.std(ddof=1) / np.sqrt(len(sd)):.4f}), "
                   f"prediction {pred:.4f} (ratio {sd.mean() / pred:.3f}), lifetime term alone {np.sqrt(1 / m):.4f} "
                   f"(observed is {(sd.mean() - np.sqrt(1 / m)) / (sd.std(ddof=1) / np.sqrt(len(sd))):.1f} se above it), "
                   f"floor {np.sqrt(4.5 / 1000):.4f} (ratio {sd.mean() / np.sqrt(4.5 / 1000):.3f}); "
                   f"m1 mean {m1.mean():.3f} (se {m1.std(ddof=1) / np.sqrt(len(m1)):.3f}), flat-prior prediction {(m + 1) / (m - 1) - 0.5:.3f} "
                   f"({(m1.mean() - (m + 1) / (m - 1) + 0.5) / (m1.std(ddof=1) / np.sqrt(len(m1))):.1f} se); "
                   f"mean 1/taubar {np.mean([np.exp(r['y'][1]) for r in rows]):.3f}")
    for m in LIFETIMES:
        C = predicted_cov(1000, m)
        rho = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
        out.append(f"% n_tau={m}: predicted rho {rho:.3f}, rho^2 = snapshot share of Var(V0) {rho ** 2:.3f} "
                   f"(check {4.5 / 1000 / C[0, 0]:.3f}), 1 - rho^2 = elasticity of Var(V0) in n_tau {1 - rho ** 2:.3f}")
    dr = {m: abs(np.mean([r["grid"]["corr"] for r in S[f"n1000_m{m}"]["rows"]])
                 - predicted_cov(1000, m)[0, 1] / np.sqrt(predicted_cov(1000, m)[0, 0] * predicted_cov(1000, m)[1, 1]))
          for m in LIFETIMES}
    out.append("% |average grid rho - predicted rho| per n_tau: " + ", ".join(f"{m} {v:.3f}" for m, v in dr.items()))
    for k, b in S.items():
        cond = []
        for r in b["rows"]:
            s1, s2, c = r["grid"]["V0"]["sd"], r["grid"]["eps"]["sd"], r["grid"]["corr"]
            w = np.linalg.eigvalsh(np.array([[s1 * s1, c * s1 * s2], [c * s1 * s2, s2 * s2]]))
            cond.append(w[1] / w[0])
        w = np.linalg.eigvalsh(predicted_cov(b["n"], b["m"]))
        out.append(f"% {k}: condition number of the grid covariance, median {np.median(cond):.1f} "
                   f"(from the predicted covariance {w[1] / w[0]:.1f})")
    for k, b in S.items():
        rows = b["rows"]
        cov = {p: sum(r["grid"][p]["q05"] <= u <= r["grid"][p]["q95"] for r in rows)
               for p, u in (("V0", U_TRUE[0]), ("eps", U_TRUE[1]))}
        above = sum(r["grid"]["V0"]["q05"] > U_TRUE[0] for r in rows)
        line = f"% {k}: 90% intervals cover V0 in {cov['V0']}/20 ({above} misses above), eps in {cov['eps']}/20"
        if b["m"] > 0:
            f05 = np.array([r["grid"]["frac"]["q05"] for r in rows])
            f95 = np.array([r["grid"]["frac"]["q95"] for r in rows])
            ferr = max(abs(r["grid"]["frac"][q] - r["grid_fine"]["frac"][q]) for r in rows for q in ("q05", "q95"))
            line += (f"; V0/Lambda 5%, 95% quantiles: medians {np.median(f05):.3f}, {np.median(f95):.3f}, "
                     f"{np.sum(f05 < 0.05)} data sets with 5% quantile < 0.05, grid error {ferr:.1e}")
        out.append(line)
    for m in (10, 30, 100):
        # flat prior on Lambda: posterior of m*taubar*Lambda is Gamma(m+1), while under the model it is Gamma(m)
        lo, hi = gamma.ppf([0.05, 0.95], m + 1)
        out.append(f"% flat-prior 90% interval for Lambda, m={m}: coverage {gamma.cdf(hi, m) - gamma.cdf(lo, m):.3f}, "
                   f"misses above {gamma.cdf(lo, m):.3f}, below {gamma.sf(hi, m):.3f}")
    out.append(f"% P(at most 15 of 20 | coverage 0.9) = {binom.cdf(15, 20, 0.9):.3f}")

    out.append("% ---- RWMH against the grid (z = (RWMH - grid) / MCSE)")
    for key in ("rwmh", "pre"):
        ran, conv = settings(S, key)
        out.append(f"% {key}: pooled over {conv} (all 20 data sets each, {20 * len(conv)} data sets); excluded {sorted(set(ran) - set(conv))}")
        out.append(f"% {key} moments, all data sets: {zline(pooled(S, conv, key, MOMENTS))}")
        if any(not passes(r[key]) for k in conv for r in S[k]["rows"]):
            npass = sum(passes(r[key]) for k in conv for r in S[k]["rows"])
            out.append(f"% {key} moments, conditional on passing ({npass} data sets): {zline(pooled(S, conv, key, MOMENTS, True))}")
            out.append(f"% {key} quantiles, conditional on passing ({npass} data sets): {zline(pooled(S, conv, key, QUANTILES, True))}")
        out.append(f"% {key} quantiles, all data sets: {zline(pooled(S, conv, key, QUANTILES))}")
        zq_fine = np.concatenate([np.array([[(r[key][p][s] - r["grid_fine"][p][s]) / r[key][p][f"mcse_{s}"]
                                             for p in ("V0", "eps") for s in QUANTILES] for r in S[k]["rows"]]).ravel() for k in conv])
        out.append(f"% {key} quantiles against the 400 x 400 grid instead: |z|>2 in {np.sum(np.abs(zq_fine) > 2)} of {zq_fine.size}")
        dev = max(abs(r[key][p][s] - r["grid"][p][s]) / r["grid"][p]["sd"] for k in conv for r in S[k]["rows"]
                  for p in ("V0", "eps") for s in QUANTILES)
        dev6 = max(abs(r[key][p][s] - r["grid"][p][s]) / r["grid"][p]["sd"] for k in conv[:6] for r in S[k]["rows"]
                   for p in ("V0", "eps") for s in QUANTILES)
        out.append(f"% {key} largest |RWMH - grid| quantile / grid sd: {dev:.3f} (first six settings {dev6:.3f})")
        for k in conv:
            zm, zq = zvals(S[k]["rows"], key, MOMENTS), zvals(S[k]["rows"], key, QUANTILES)
            out.append(f"%   {key} {k}: moments |z|<=2 in {np.sum(np.abs(zm) <= 2)} of {zm.size}, "
                       f"quantiles |z|>2 in {np.sum(np.abs(zq) > 2)} of {zq.size}")
        zx = pooled(S, sorted(set(ran) - set(conv)), key, MOMENTS) if set(ran) - set(conv) else np.array([])
        if zx.size:
            out.append(f"% {key} excluded settings, moments (not used): {zline(zx)}")

    C = json.loads((RES / "mcse_check.json").read_text())
    for key, blk in C.items():
        ratios = [v for c in blk.values() for v in c["ratio_median"].values()]
        fr = {k: c["frac_outside_2"] for k, c in blk.items()}
        for k, c in blk.items():
            out.append(f"%   MCSE check {key} {k}: spread/MCSE medians in [{min(c['ratio_median'].values()):.2f}, "
                       f"{max(c['ratio_median'].values()):.2f}], |z|>2 fraction {c['frac_outside_2']:.3f}")
        out.append(f"% MCSE check, {key} ({next(iter(blk.values()))['K']} repeats, settings {list(blk)}): "
                   f"spread/MCSE medians in [{min(ratios):.2f}, {max(ratios):.2f}]; |z|>2 fraction of "
                   f"{next(iter(blk.values()))['n_z']} per setting: " + ", ".join(f"{k} {v:.3f}" for k, v in fr.items()))
    out.append(f"% P(|N(0,1)| > 2) = {2 * norm.sf(2):.3f}, expected number outside [-2,2] of 80 values {80 * 2 * norm.sf(2):.1f}")
    return out

def main():
    FIG.mkdir(exist_ok=True)
    S = json.loads((RES / "summary.json").read_text())
    fig_posteriors()
    fig_snapshots_only()
    fig_widths(S)
    fig_agreement(S)
    tables(S)

if __name__ == "__main__":
    main()