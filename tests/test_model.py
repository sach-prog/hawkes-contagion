import numpy as np
from hawkes.model import MultivariateHawkes, PoissonBaseline

MU = np.array([0.05, 0.04])
ALPHA = np.array([[0.3, 0.2], [0.0, 0.25]])
BETA = np.array([1.0, 0.8])


def test_simulated_rates_match_theory():
    m = MultivariateHawkes(MU, ALPHA, BETA)
    t, k = m.simulate(40000, seed=0)
    emp = np.bincount(k) / 40000
    assert np.allclose(emp, m.stationary_rates(), rtol=0.1)


def test_poisson_case_reduces_to_poisson_likelihood():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 1000, 300))
    k = rng.integers(0, 2, 300)
    p = PoissonBaseline().fit(t, k, T=1000)
    h = MultivariateHawkes(p.rate, np.zeros((2, 2)), np.ones(2))
    assert np.isclose(h.loglik(t, k, 0, 1000), p.ll)


def test_recovers_parameters():
    m = MultivariateHawkes(MU, ALPHA, BETA)
    t, k = m.simulate(30000, seed=3)
    f = MultivariateHawkes().fit(t, k, T=30000, compute_se=False)
    assert np.abs(f.alpha - ALPHA).max() < 0.07
    assert np.allclose(f.mu, MU, rtol=0.2)


def test_residuals_are_exponential_under_true_model():
    m = MultivariateHawkes(MU, ALPHA, BETA)
    t, k = m.simulate(20000, seed=5)
    assert all(r.pvalue > 0.01 for r in m.ks_tests(t, k))


def test_mask_fixes_cross_terms_at_zero():
    m = MultivariateHawkes(MU, ALPHA, BETA)
    t, k = m.simulate(10000, seed=7)
    f = MultivariateHawkes().fit(t, k, T=10000, mask=np.eye(2, dtype=bool), compute_se=False)
    assert f.alpha[0, 1] == 0 and f.alpha[1, 0] == 0


def test_grouped_decay_recovers_two_speeds():
    beta = np.array([[2.0, 0.2], [2.0, 0.2]])  # fast from source 0, slow from source 1
    m = MultivariateHawkes(MU, np.array([[0.2, 0.3], [0.1, 0.3]]), beta)
    t, k = m.simulate(40000, seed=11)
    f = MultivariateHawkes().fit(t, k, T=40000, compute_se=False, beta_groups=[0, 1])
    assert np.allclose(f.beta, beta, rtol=0.35)


def test_ties_do_not_excite_each_other():
    from hawkes.model import _loglik_target
    t = np.array([1.0, 1.0, 5.0])
    k = np.array([0, 1, 0])
    ll = _loglik_target(t, k, 1, 0.1, np.array([0.5, 0.0]), np.array([1.0, 1.0]), 0.0, 5.0)
    # the bank-0 event at t = 1 must not raise bank 1's intensity at the same instant
    expected = np.log(0.1) - 0.1 * 5 - 0.5 * (1 - np.exp(-4.0))
    assert np.isclose(ll, expected)
