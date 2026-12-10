import numpy as np
from scipy.special import digamma, gammaln, ndtri
from scipy.stats import beta

V0_MAX, EPS_MAX = 2.0, 5.0

def omega(eps):
    return np.sqrt(1.0 + 2.0 * np.asarray(eps, dtype=float))

def decay_rate(V0, eps):
    return np.asarray(V0, dtype=float) + 0.5 * (omega(eps) - 1.0)

def a_n(n):
    return digamma(n / 2.0) - np.log(n / 2.0)

def b_m(m):
    return np.log(m) - digamma(m)

def forward(u, n, m):
    """G(u), the noise-free data.  Here u has shape (..., 2), and the output has shape (..., k), with k = 1 when m = 0."""
    u = np.asarray(u, dtype=float)
    V0, eps = u[..., 0], u[..., 1]
    g1 = -np.log1p(omega(eps)) + a_n(n)
    if m == 0:
        return g1[..., None]
    g2 = np.log(decay_rate(V0, eps)) + b_m(m)
    return np.stack([g1, g2], axis=-1)

def log_nu(eta, n, m):
    """Log density of the centered noise eta, of shape (..., k)."""
    eta = np.asarray(eta, dtype=float)
    # eta_1 = log(Z/n) - a_n with Z ~ chi^2_n = Gamma(n/2, scale 2), so the density of log Z is f(z) z
    z = n * np.exp(eta[..., 0] + a_n(n))
    k = n / 2.0
    out = k * np.log(z / 2.0) - z / 2.0 - gammaln(k)
    if m > 0:
        # eta_2 = -log(W/m) - b_m with W ~ Gamma(m, 1), so the density of log W is f(w) w
        w = m * np.exp(-(eta[..., 1] + b_m(m)))
        out = out + m * np.log(w) - w - gammaln(m)
    return out

def log_prior(u):
    u = np.asarray(u, dtype=float)
    inside = (u[..., 0] >= 0) & (u[..., 0] <= V0_MAX) & (u[..., 1] >= 0) & (u[..., 1] <= EPS_MAX)
    return np.where(inside, -np.log(V0_MAX * EPS_MAX), -np.inf)

def log_posterior(u, y, n, m):
    """Unnormalized log posterior log nu(y - G(u)) + log rho(u), where y broadcasts against u[..., 0]."""
    u = np.asarray(u, dtype=float)
    lp = log_prior(u)
    ok = np.isfinite(lp)
    out = np.full(lp.shape, -np.inf)
    if np.any(ok):
        uu = np.where(ok[..., None], u, 1.0)          # any point inside the box, so that G is defined
        ll = log_nu(np.asarray(y) - forward(uu, n, m), n, m)
        out = np.where(ok, ll + lp, -np.inf)
    return out

def simulate(u_true, n, m, rng):
    """Draws n snapshots and m lifetimes at u_true and returns y = (log S, -log taubar)."""
    V0, eps = u_true
    x = rng.normal(0.0, 1.0 / np.sqrt(1.0 + omega(eps)), size=n)
    y = [np.log(np.mean(x ** 2))]
    if m > 0:
        tau = rng.exponential(1.0 / decay_rate(V0, eps), size=m)
        y.append(-np.log(np.mean(tau)))
    return np.array(y)


#--------------------------------------------------------------------------------------------
# Grid posterior
#--------------------------------------------------------------------------------------------
def grid_posterior(y, n, m, n_v=200, n_e=200):
    """Posterior on the cell midpoints of [0, 2] x [0, 5], normalized by a midpoint sum (Algorithm 1)."""
    v = (np.arange(n_v) + 0.5) * V0_MAX / n_v
    e = (np.arange(n_e) + 0.5) * EPS_MAX / n_e
    U = np.stack(np.meshgrid(v, e, indexing="ij"), axis=-1)      # (n_v, n_e, 2)
    lp = log_posterior(U, y, n, m)
    w = (V0_MAX / n_v) * (EPS_MAX / n_e)
    p = np.exp(lp - lp.max())
    p /= p.sum() * w
    return v, e, p

def _marginal_summary(x, px, h):
    """Mean, sd and 5%/50%/95% quantiles of a density px on the midpoints x with spacing h, taken as piecewise constant."""
    mass = px * h
    mass = mass / mass.sum()
    mean = float(np.sum(mass * x))
    sd = float(np.sqrt(np.sum(mass * (x - mean) ** 2)))
    edges = np.concatenate([[x[0] - h / 2], x + h / 2])
    cdf = np.concatenate([[0.0], np.cumsum(mass)])
    q = np.interp([0.05, 0.5, 0.95], cdf, edges)
    return dict(mean=mean, sd=sd, q05=float(q[0]), q50=float(q[1]), q95=float(q[2]))

def grid_summary(v, e, p):
    hv, he = v[1] - v[0], e[1] - e[0]
    pv = p.sum(axis=1) * he
    pe = p.sum(axis=0) * hv
    out = {"V0": _marginal_summary(v, pv, hv), "eps": _marginal_summary(e, pe, he)}
    out["corr"] = grid_correlation(v, e, p)
    return out, pv, pe

def grid_correlation(v, e, p):
    """Posterior correlation of V0 and eps, as a sum over the cell midpoints."""
    V, E = np.meshgrid(v, e, indexing="ij")
    mass = p / p.sum()
    mv, me = np.sum(mass * V), np.sum(mass * E)
    cvv, cee = np.sum(mass * (V - mv) ** 2), np.sum(mass * (E - me) ** 2)
    return float(np.sum(mass * (V - mv) * (E - me)) / np.sqrt(cvv * cee))

def grid_external_fraction(v, e, p, probs=(0.05, 0.5, 0.95)):
    """Posterior quantiles of the external fraction V0 / Lambda_u, from the cell masses sorted by its value at each midpoint."""
    V, E = np.meshgrid(v, e, indexing="ij")
    r = (V / decay_rate(V, E)).ravel()
    mass = p.ravel() / p.sum()
    order = np.argsort(r)
    cdf = np.cumsum(mass[order]) - 0.5 * mass[order]
    q = np.interp(probs, cdf, r[order])
    return dict(zip(("q05", "q50", "q95"), map(float, q)))


#--------------------------------------------------------------------------------------------
# Random-walk Metropolis-Hastings, run for many independent chains at once (isotropic or preconditioned)
#--------------------------------------------------------------------------------------------

def _noise(rng, C, chol):
    """Proposal increments before scaling for C chains, xi ~ N(0, I_2), or chol @ xi ~ N(0, chol chol^T) when we precondition."""
    xi = rng.standard_normal((C, 2))
    return xi if chol is None else xi @ chol.T

def rwmh(y, n, m, u0, step, n_steps, rng, chol=None):
    """Runs C independent chains at once with proposal N(u, step^2 chol chol^T), accepted with probability min(1, pi(v)/pi(u)).

    Here y is (C, k), with one row of data per chain, u0 is (C, 2), and step is (C,), the proposal scales beta^{1/2}.
    Note that C in the code is the number of chains, while chol is the Cholesky factor of the fixed proposal covariance
    (the C of the report), with chol=None giving the isotropic proposal.  Returns the chains, of shape
    (n_steps + 1, C, 2), and the acceptance rate of each chain.
    """
    C = u0.shape[0]
    u = u0.copy()
    lp = log_posterior(u, y, n, m)
    out = np.empty((n_steps + 1, C, 2))
    out[0] = u
    acc = np.zeros(C)
    for t in range(n_steps):
        v = u + step[:, None] * _noise(rng, C, chol)
        lpv = log_posterior(v, y, n, m)
        accept = np.log(rng.uniform(size=C)) < lpv - lp
        u = np.where(accept[:, None], v, u)
        lp = np.where(accept, lpv, lp)
        acc += accept
        out[t + 1] = u
    return out, acc / n_steps

def tune_step(y, n, m, rng, n_tune=2000, target=0.3, step0=0.5, chol=None):
    """Tuning stage of Algorithm 2, which starts each chain from the prior and moves log(step) by (alpha - target)/sqrt(t)."""
    C = y.shape[0]
    u = np.column_stack([rng.uniform(0, V0_MAX, C), rng.uniform(0, EPS_MAX, C)])
    lp = log_posterior(u, y, n, m)
    log_step = np.full(C, np.log(step0))
    for t in range(n_tune):
        v = u + np.exp(log_step)[:, None] * _noise(rng, C, chol)
        lpv = log_posterior(v, y, n, m)
        alpha = np.exp(np.minimum(0.0, lpv - lp))
        accept = rng.uniform(size=C) < alpha
        u = np.where(accept[:, None], v, u)
        lp = np.where(accept, lpv, lp)
        log_step += (alpha - target) / np.sqrt(t + 1.0)
    return np.exp(log_step)


#--------------------------------------------------------------------------------------------
# Convergence diagnostics (rank-normalized split R-hat and effective sample size, Vehtari et al. 2021)
#--------------------------------------------------------------------------------------------

def _split(x):
    """Splits each of the M chains of x (N, M) in half, giving (N//2, 2M) half chains."""
    h = x.shape[0] // 2
    return np.concatenate([x[:h], x[-h:]], axis=1)

def _rank_normalize(x):
    """Normal scores (r - 3/8) / (S + 1/4) of the ranks r of all S pooled draws (Vehtari et al. 2021, Section 4.1).

    Note that the double argsort gives tied draws distinct ranks, while Vehtari et al. use average ranks.  The
    README explains why we kept this version and how little it changes.
    """
    r = np.argsort(np.argsort(x, axis=None)).reshape(x.shape) + 1.0
    return ndtri((r - 3.0 / 8.0) / (x.size + 0.25))

def _rhat(x):
    N, M = x.shape
    B = N * np.var(x.mean(axis=0), ddof=1)
    W = np.mean(np.var(x, axis=0, ddof=1))
    return float(np.sqrt(((N - 1) / N * W + B / N) / W))

def rhat(x):
    """Rank-normalized split R-hat, the larger of the bulk and folded values."""
    xs = _split(x)
    folded = np.abs(xs - np.median(xs))
    return max(_rhat(_rank_normalize(xs)), _rhat(_rank_normalize(folded)))

def _ess(x):
    N, M = x.shape
    xc = x - x.mean(axis=0)
    f = np.fft.rfft(xc, n=2 * N, axis=0)
    acov = np.fft.irfft(f * np.conj(f), axis=0)[:N] / N
    chain_var = acov[0] * N / (N - 1)
    W = chain_var.mean()
    var_plus = (N - 1) / N * W + np.var(x.mean(axis=0), ddof=1)
    rho = 1.0 - (W - acov.mean(axis=1)) / var_plus
    rho[0] = 1.0
    # Geyer's initial positive and monotone sequence
    P = rho[:-1:2] + rho[1::2]
    k = np.argmax(P < 0) if np.any(P < 0) else len(P)
    P = np.minimum.accumulate(P[:k])
    tau = -1.0 + 2.0 * P.sum()
    return float(N * M / max(tau, 1.0 / np.log10(N * M)))

def ess_bulk(x):
    return _ess(_rank_normalize(_split(x)))

def ess_basic(x):
    """Split-chain ESS of x itself, without rank normalization.

    We use it for the squared deviations in the MCSE of a standard deviation (run_experiments.mcse_sd).  Note that
    the MCSE of a mean (run_experiments.mcse_mean) is called with ess_bulk instead, as an approximation that
    check_mcse.py tests, although the standard choice for a mean would be this function.
    """
    return _ess(_split(x))

def ess_tail(x):
    xs = _split(x)
    q05, q95 = np.quantile(xs, [0.05, 0.95])
    return min(_ess((xs <= q05).astype(float)), _ess((xs <= q95).astype(float)))

def mcse_quantile(x, prob):
    """MCSE of the prob-quantile of chains x (N, M), as in Vehtari et al. (2021), Section 4.4.

    The ESS of the indicator I(x <= q) gives a Beta(S p + 1, S (1 - p) + 1) law for the probability mass below
    the estimated quantile, whose 0.1587 and 0.8413 quantiles pick two of the sorted draws, and the MCSE is half
    the distance between them.
    """
    xs = _split(x)
    q = np.quantile(xs, prob)
    S = _ess((xs <= q).astype(float))
    a = beta.ppf([0.1586553, 0.8413447], S * prob + 1, S * (1 - prob) + 1)
    s = np.sort(xs, axis=None)
    T = s.size
    lo = s[max(int(np.floor(a[0] * T)), 1) - 1]
    hi = s[min(int(np.ceil(a[1] * T)), T) - 1]
    return float((hi - lo) / 2)