"""
Multivariate Hawkes process with exponential kernels.

Intensity of component i:

    lambda_i(t) = mu_i + sum_j alpha_ij * beta_ij * sum_{t_k^j < t} exp(-beta_ij (t - t_k^j))

Parametrisation
---------------
mu    : (D,)   baseline (exogenous) event rates
alpha : (D, D) branching matrix. alpha[i, j] is the expected number of
               i-events directly triggered by ONE j-event (the kernel's integral).
               Off-diagonal entries are cross-excitation ("contagion"),
               diagonal entries are self-excitation.
beta  : (D, D) decay rates (half-life of excitation = ln 2 / beta_ij). By default
               there is one decay per target (beta_ij = beta_i); with `beta_groups`
               the decay depends on the target and the source's group, e.g.
               region, so a same-day cross-Atlantic effect and a slower
               within-region effect can have different speeds.

The process is stationary iff the spectral radius of alpha is < 1.

Because the log-likelihood separates across target components, each row
(mu_i, alpha[i, :], beta[i, :]) is fitted independently by maximum likelihood.
All likelihood loops are O(N * D) using the exponential-kernel recursion.
Events with identical timestamps do not excite each other (needed for
daily data, where same-day co-movements are common shocks, not contagion).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy import stats

try:  # numba is optional: big speed-up, same results without it
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# ---------------------------------------------------------------------------
# Fast kernels
# ---------------------------------------------------------------------------
@njit(cache=True)
def _loglik_target(times, marks, i, mu_i, alpha_row, beta_row, t0, t1):
    """Log-likelihood of component i's events on [t0, t1), using all
    events before t1 as conditioning history."""
    D = alpha_row.shape[0]
    S = np.zeros(D)          # S[j] = sum_k exp(-beta_ij (t - t_k^j))
    pending = np.zeros(D)    # events at the current timestamp (ties do not excite each other)
    last_t = 0.0
    ll = 0.0
    comp = mu_i * (t1 - t0)  # compensator over [t0, t1)
    for k in range(times.shape[0]):
        t = times[k]
        if t >= t1:
            break
        if t > last_t:
            for j in range(D):
                S[j] = (S[j] + pending[j]) * np.exp(-beta_row[j] * (t - last_t))
                pending[j] = 0.0
        last_t = t
        m = marks[k]
        if t >= t0 and m == i:
            lam = mu_i
            for j in range(D):
                lam += alpha_row[j] * beta_row[j] * S[j]
            if lam <= 0.0:
                return -1e300
            ll += np.log(lam)
        # contribution of this event to the compensator on [t0, t1)
        start = t if t > t0 else t0
        b = beta_row[m]
        comp += alpha_row[m] * (np.exp(-b * (start - t)) - np.exp(-b * (t1 - t)))
        pending[m] += 1.0
    return ll - comp


@njit(cache=True)
def _compensator_at_events(times, marks, i, mu_i, alpha_row, beta_row):
    """Integrated intensity Lambda_i(t) evaluated at each event of component i."""
    D = alpha_row.shape[0]
    n_i = 0
    for k in range(times.shape[0]):
        if marks[k] == i:
            n_i += 1
    out = np.empty(n_i)
    S = np.zeros(D)
    last_t = 0.0
    cum = 0.0
    c = 0
    for k in range(times.shape[0]):
        t = times[k]
        dt = t - last_t
        # integral of the excitation part over (last_t, t]
        exc = 0.0
        for j in range(D):
            decay = np.exp(-beta_row[j] * dt)
            exc += alpha_row[j] * S[j] * (1.0 - decay)
            S[j] *= decay
        cum += mu_i * dt + exc
        last_t = t
        if marks[k] == i:
            out[c] = cum
            c += 1
        S[marks[k]] += 1.0
    return out


@njit(cache=True)
def _intensity_grid(times, marks, grid, mu, alpha, beta):
    D = mu.shape[0]
    G = grid.shape[0]
    out = np.empty((G, D))
    for g in range(G):
        for i in range(D):
            out[g, i] = mu[i]
    for k in range(times.shape[0]):
        t = times[k]
        m = marks[k]
        for g in range(G):
            if grid[g] > t:
                for i in range(D):
                    out[g, i] += alpha[i, m] * beta[i, m] * np.exp(-beta[i, m] * (grid[g] - t))
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class HawkesFit:
    loglik: float
    n_params: int
    n_events: int
    se_alpha: np.ndarray | None = None
    converged: list = field(default_factory=list)

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.n_params * np.log(self.n_events) - 2 * self.loglik


class MultivariateHawkes:
    def __init__(self, mu=None, alpha=None, beta=None, names=None):
        self.mu = None if mu is None else np.asarray(mu, float)
        self.alpha = None if alpha is None else np.asarray(alpha, float)
        self.beta = None if beta is None else _as_matrix(beta, len(self.mu))
        self.names = names
        self.fit_result: HawkesFit | None = None

    # ---------------- properties ----------------
    @property
    def dim(self) -> int:
        return len(self.mu)

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.alpha))))

    @property
    def is_stationary(self) -> bool:
        return self.spectral_radius < 1

    def stationary_rates(self) -> np.ndarray:
        """Long-run event rates: (I - alpha)^-1 mu."""
        return np.linalg.solve(np.eye(self.dim) - self.alpha, self.mu)

    def endogeneity(self) -> np.ndarray:
        """Share of each component's events that are triggered by other
        events (rather than exogenous), in the stationary regime."""
        lam = self.stationary_rates()
        return 1 - self.mu / lam

    def half_lives(self) -> np.ndarray:
        """(D, D) matrix of half-lives, ln 2 / beta_ij, in time units."""
        return np.log(2) / self.beta

    def effective_half_lives(self) -> np.ndarray:
        """Per target: half-life averaged over sources, weighted by alpha."""
        w = self.alpha.sum(1)
        hl = (self.alpha * self.half_lives()).sum(1)
        return np.where(w > 0, hl / np.where(w > 0, w, 1), np.median(self.half_lives(), 1))

    # ---------------- simulation ----------------
    def simulate(self, T: float, seed: int | None = None):
        """Ogata thinning. Returns (times, marks) sorted by time."""
        rng = np.random.default_rng(seed)
        D = self.dim
        E = np.zeros((D, D))  # E[i, j] = sum_k exp(-beta_ij (t - t_k^j))
        t = 0.0
        times, marks = [], []
        while True:
            lam = self.mu + (self.alpha * self.beta * E).sum(axis=1)
            lam_bar = lam.sum()  # intensity only decays until the next event
            w = rng.exponential(1 / lam_bar)
            t_new = t + w
            if t_new >= T:
                break
            E *= np.exp(-self.beta * w)
            t = t_new
            lam = self.mu + (self.alpha * self.beta * E).sum(axis=1)
            u = rng.uniform() * lam_bar
            if u <= lam.sum():
                m = int(np.searchsorted(np.cumsum(lam), u))
                m = min(m, D - 1)
                times.append(t)
                marks.append(m)
                E[:, m] += 1.0
        return np.array(times), np.array(marks, dtype=np.int64)

    # ---------------- likelihood ----------------
    def loglik(self, times, marks, t0=0.0, t1=None) -> float:
        times, marks = _prep(times, marks)
        t1 = times[-1] if t1 is None else t1
        return float(sum(
            _loglik_target(times, marks, i, self.mu[i], self.alpha[i], self.beta[i], t0, t1)
            for i in range(self.dim)))

    # ---------------- estimation ----------------
    def fit(self, times, marks, T=None, D=None, n_starts=3, seed=0,
            beta_bounds=(1e-3, 1e3), compute_se=True, names=None, mask=None,
            beta_groups=None):
        """Maximum-likelihood fit on [0, T]. Each target row is fitted
        separately (the likelihood is separable), with multi-start L-BFGS-B.

        mask : optional (D, D) boolean array; alpha[i, j] is fixed at 0 where
               mask is False. mask = np.eye(D, dtype=bool) gives the
               "no contagion" model (self-excitation only).
        beta_groups : optional length-D integer array assigning each SOURCE to a
               group; each target then gets one decay rate per group."""
        times, marks = _prep(times, marks)
        T = float(times[-1]) if T is None else float(T)
        D = int(marks.max()) + 1 if D is None else D
        self.names = names or self.names
        rng = np.random.default_rng(seed)

        groups = np.zeros(D, np.int64) if beta_groups is None else np.asarray(beta_groups, np.int64)
        G = int(groups.max()) + 1
        mu, alpha, beta = np.zeros(D), np.zeros((D, D)), np.zeros((D, D))
        se = np.full((D, D), np.nan)
        total_ll, converged = 0.0, []
        counts = np.bincount(marks, minlength=D)
        mask = np.ones((D, D), bool) if mask is None else np.asarray(mask, bool)

        for i in range(D):
            def nll(p):
                return -_loglik_target(times, marks, i, p[0], p[1:D + 1], p[D + 1:][groups], 0.0, T)

            bounds = ([(1e-10, None)] + [(0.0, 5.0) if mask[i, j] else (0.0, 0.0) for j in range(D)]
                      + [beta_bounds] * G)
            best = None
            base = max(counts[i], 1) / T
            # deterministic starts over a grid of half-lives (slow -> fast), then random ones:
            # a single random start can get stuck at the degenerate "no excitation" optimum
            beta_grid = np.log(2) / np.array([20.0, 3.0, 0.5])
            for s in range(max(n_starts, len(beta_grid))):
                if s < len(beta_grid):
                    p0 = np.concatenate([[0.5 * base], 0.05 * mask[i], np.full(G, beta_grid[s])])
                else:
                    p0 = np.concatenate([[base * rng.uniform(0.3, 0.9)],
                                         rng.uniform(0.0, 0.3, D) * mask[i],
                                         np.exp(rng.uniform(np.log(0.03), np.log(10.0), G))])
                p0[D + 1:] = np.clip(p0[D + 1:], *beta_bounds)
                r = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
                if best is None or r.fun < best.fun:
                    best = r
            p = best.x
            mu[i], alpha[i], beta[i] = p[0], p[1:D + 1], p[D + 1:][groups]
            total_ll += -best.fun
            converged.append(bool(best.success))
            if compute_se:
                se[i] = _alpha_standard_errors(nll, p, D)

        self.mu, self.alpha, self.beta = mu, alpha, beta
        self.fit_result = HawkesFit(loglik=total_ll, n_params=int(D + D * G + mask.sum()),
                                    n_events=len(times), se_alpha=se,
                                    converged=converged)
        return self

    # ---------------- diagnostics ----------------
    def residuals(self, times, marks):
        """Time-rescaling theorem: the compensator increments between
        consecutive events of each component are i.i.d. Exp(1) if the model
        is correct. Returns a list of arrays, one per component."""
        times, marks = _prep(times, marks)
        out = []
        for i in range(self.dim):
            L = _compensator_at_events(times, marks, i, self.mu[i], self.alpha[i], self.beta[i])
            out.append(np.diff(np.concatenate([[0.0], L])))
        return out

    def ks_tests(self, times, marks):
        """Kolmogorov-Smirnov test of residuals against Exp(1)."""
        return [stats.kstest(r, "expon") for r in self.residuals(times, marks)]

    def intensity(self, times, marks, grid):
        times, marks = _prep(times, marks)
        return _intensity_grid(times, marks, np.asarray(grid, float),
                               self.mu, self.alpha, self.beta)

    def summary(self) -> str:
        names = self.names or [f"x{i}" for i in range(self.dim)]
        w = max(len(n) for n in names) + 2
        lines = ["Multivariate Hawkes (exponential kernel)",
                 f"  spectral radius = {self.spectral_radius:.3f} "
                 f"({'stationary' if self.is_stationary else 'NON-stationary'})"]
        if self.fit_result:
            f = self.fit_result
            lines.append(f"  log-lik = {f.loglik:.2f}   AIC = {f.aic:.2f}   BIC = {f.bic:.2f}")
        lines.append("")
        lines.append("  " + "".ljust(w) + "mu".rjust(9) + "half-life*".rjust(11) + "endog.".rjust(9))
        endo = self.endogeneity() if self.is_stationary else np.full(self.dim, np.nan)
        for i, n in enumerate(names):
            lines.append("  " + n.ljust(w) + f"{self.mu[i]:9.4f}{self.effective_half_lives()[i]:11.3f}{endo[i]:9.2f}")
        lines.append("  * alpha-weighted average half-life of the excitation received (time units)")
        lines.append("")
        lines.append("  Branching matrix alpha[target, source]:")
        lines.append("  " + "".ljust(w) + "".join(n[:8].rjust(9) for n in names))
        for i, n in enumerate(names):
            lines.append("  " + n.ljust(w) + "".join(f"{a:9.3f}" for a in self.alpha[i]))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class PoissonBaseline:
    """Homogeneous multivariate Poisson process (no excitation)."""

    def fit(self, times, marks, T=None, D=None):
        times, marks = _prep(times, marks)
        T = float(times[-1]) if T is None else float(T)
        D = int(marks.max()) + 1 if D is None else D
        self.rate = np.bincount(marks, minlength=D) / T
        self.n_params = D
        self.n_events = len(times)
        self.ll = self.loglik(times, marks, 0.0, T)
        return self

    def loglik(self, times, marks, t0=0.0, t1=None):
        times, marks = _prep(times, marks)
        t1 = times[-1] if t1 is None else t1
        sel = (times >= t0) & (times < t1)
        counts = np.bincount(marks[sel], minlength=len(self.rate))
        rate = np.maximum(self.rate, 1e-300)
        return float((counts * np.log(rate)).sum() - self.rate.sum() * (t1 - t0))

    @property
    def aic(self):
        return 2 * self.n_params - 2 * self.ll


def _as_matrix(beta, D):
    beta = np.asarray(beta, float)
    return np.repeat(beta[:, None], D, axis=1) if beta.ndim == 1 else beta


def _prep(times, marks):
    times = np.asarray(times, dtype=np.float64)
    marks = np.asarray(marks, dtype=np.int64)
    order = np.argsort(times, kind="stable")
    return times[order], marks[order]


def _alpha_standard_errors(nll, p, D, h=1e-4):
    """Standard errors for alpha from a finite-difference Hessian of the
    negative log-likelihood. Entries estimated on the boundary (alpha = 0)
    get NaN because asymptotic normality fails there."""
    k = len(p)
    H = np.zeros((k, k))
    steps = h * np.maximum(np.abs(p), 1e-2)
    for a in range(k):
        for b in range(a, k):
            ea, eb = np.zeros(k), np.zeros(k)
            ea[a], eb[b] = steps[a], steps[b]
            f = (nll(p + ea + eb) - nll(p + ea - eb) - nll(p - ea + eb) + nll(p - ea - eb))
            H[a, b] = H[b, a] = f / (4 * steps[a] * steps[b])
    interior = np.ones(k, bool)
    interior[1:D + 1] = p[1:D + 1] > 1e-3
    se = np.full(D, np.nan)
    try:
        cov = np.linalg.inv(H[np.ix_(interior, interior)])
        diag = np.full(k, np.nan)
        diag[interior] = np.sqrt(np.clip(np.diag(cov), 0, None))
        se = diag[1:D + 1]
    except np.linalg.LinAlgError:
        pass
    return se
