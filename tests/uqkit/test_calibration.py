"""Calibration engines against the conjugate linear-Gaussian posterior."""

import numpy as np

from uqkit.calibration import (
    GaussianLikelihood,
    LogPosterior,
    adaptive_metropolis,
    effective_sample_size,
    empirical_coverage,
    ensemble_sampler,
    laplace_approximation,
    mcse_mean,
    normal_prior,
    smc_sampler,
    split_rhat,
    summary,
    uniform_prior,
)

D, K, TAU, SIG = 3, 6, 2.0, 0.5
RNG = np.random.default_rng(42)
G = RNG.normal(size=(K, D))
BOUNDS = (np.full(D, -10.0), np.full(D, 10.0))


def analytic(y, extra_var=0.0):
    P = np.eye(D) / TAU**2 + G.T @ G / (SIG**2 + extra_var)
    cov = np.linalg.inv(P)
    return cov @ G.T @ y / (SIG**2 + extra_var), cov


def problem(extra_var=0.0, seed=1):
    r = np.random.default_rng(seed)
    th = r.normal(0, TAU, D)
    y = G @ th + r.normal(0, SIG, K)
    ev = np.full(K, extra_var)
    pred = (lambda t: (G @ t, ev)) if extra_var else (lambda t: G @ t)
    ll = GaussianLikelihood(y, SIG**2, pred)
    lp = LogPosterior(ll, normal_prior(np.zeros(D), np.full(D, TAU)), bounds=BOUNDS)
    return y, lp, ll


def check(samples, mean, cov, mcse_k=5, cov_tol=0.12):
    flat = samples.reshape(-1, D)
    se = mcse_mean(samples)
    assert np.all(np.abs(flat.mean(0) - mean) < mcse_k * se + 1e-3)
    np.testing.assert_allclose(
        np.cov(flat.T),
        cov,
        rtol=0,
        atol=cov_tol * np.sqrt(np.outer(np.diag(cov), np.diag(cov))).max(),
    )


def test_likelihood_forms_and_batch():
    y, lp, ll = problem()
    th = RNG.normal(size=(5, D))
    b = ll.log_prob_batch(th)
    np.testing.assert_allclose(b, [ll(t) for t in th])
    llb = GaussianLikelihood(y, np.full(K, SIG**2), lambda T: T @ G.T, batched=True)
    np.testing.assert_allclose(llb.log_prob_batch(th), b)
    ref = -0.5 * np.sum((y - G @ th[0]) ** 2) / SIG**2 - K * np.log(SIG * np.sqrt(2 * np.pi))
    assert abs(ll(th[0]) - ref) < 1e-10
    assert lp(np.full(D, 11.0)) == -np.inf
    assert np.isinf(uniform_prior([0, 0], [1, 1])(np.array([2.0, 0.5])))


def test_laplace_exact_for_gaussian():
    y, lp, _ = problem()
    m, C = analytic(y)
    res = laplace_approximation(lp, BOUNDS, n_starts=3)
    np.testing.assert_allclose(res.mean, m, atol=1e-4)
    np.testing.assert_allclose(res.cov, C, rtol=1e-2, atol=1e-4)
    assert res.sample(10).shape == (10, D)


def test_adaptive_metropolis_and_diagnostics():
    y, lp, _ = problem()
    m, C = analytic(y)
    x0 = np.random.default_rng(0).normal(size=(4, D))
    r = adaptive_metropolis(lp, x0, n_draws=3000, n_burn=1500, thin=2, seed=3)
    check(r.samples, m, C)
    assert np.all(split_rhat(r.samples) < 1.05)
    assert np.all(split_rhat(r.samples, rank_normalised=True) < 1.05)
    assert np.all(effective_sample_size(r.samples) > 400)
    assert np.all((r.acceptance > 0.1) & (r.acceptance < 0.7))
    assert "rhat" in summary(r.samples, ["a", "b", "c"])


def test_ensemble_sampler():
    y, lp, _ = problem()
    m, C = analytic(y)
    x0 = np.random.default_rng(1).normal(size=(16, D))
    r = ensemble_sampler(lp, x0, n_draws=1500, n_burn=500, thin=2, seed=4)
    assert r.samples.shape == (16, 1500, D)
    check(r.samples, m, C, mcse_k=6)
    assert np.all(r.acceptance > 0.2)


def test_smc_recovers_posterior_and_evidence():
    y, lp, ll = problem()
    m, C = analytic(y)
    prior = normal_prior(np.zeros(D), np.full(D, TAU))
    res = smc_sampler(
        ll.log_prob_batch,
        prior,
        lambda n, rng: rng.normal(0, TAU, (n, D)),
        n_particles=3000,
        seed=5,
    )
    flat = res.particles
    assert np.all(np.abs(flat.mean(0) - m) < 5 * np.sqrt(np.diag(C) / 300))
    np.testing.assert_allclose(np.cov(flat.T), C, atol=0.12 * C.diagonal().max())
    # exact log evidence: y ~ N(0, SIG^2 I + TAU^2 G G^T)
    S = SIG**2 * np.eye(K) + TAU**2 * G @ G.T
    exact = -0.5 * (y @ np.linalg.solve(S, y) + np.linalg.slogdet(S)[1] + K * np.log(2 * np.pi))
    assert abs(res.log_evidence - exact) < 0.5
    assert res.temperatures[-1] == 1.0


def test_surrogate_variance_inflates_posterior():
    v = 0.8
    y, lp, _ = problem(extra_var=v)
    m, C = analytic(y, v)
    _, C0 = analytic(y, 0.0)
    assert np.trace(C) > np.trace(C0)
    res = laplace_approximation(lp, BOUNDS, n_starts=3)
    np.testing.assert_allclose(res.cov, C, rtol=1e-2, atol=1e-4)
    r = adaptive_metropolis(lp, np.zeros((3, D)), n_draws=3000, n_burn=1500, seed=6)
    check(r.samples, m, C)


def test_rhat_detects_non_mixed_chains():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 1000))
    bad = good + np.array([0, 0, 3, 3])[:, None]
    assert split_rhat(good) < 1.02 and split_rhat(bad) > 1.5
    assert split_rhat(rng.normal(size=(4, 1000, 2))).shape == (2,)
    ar = np.zeros((4, 2000))  # AR(1) rho=0.9: ESS ~ N (1-rho)/(1+rho)
    e = rng.normal(size=(4, 2000))
    for t in range(1, 2000):
        ar[:, t] = 0.9 * ar[:, t - 1] + e[:, t]
    assert 0.5 * 8000 * 0.0526 < effective_sample_size(ar) < 2.0 * 8000 * 0.0526


def test_coverage_near_nominal():
    r = np.random.default_rng(7)
    J, levels = 400, (0.5, 0.8, 0.95)
    truths, sets = [], []
    for _ in range(J):
        th = r.normal(0, TAU, D)
        y = G @ th + r.normal(0, SIG, K)
        m, C = analytic(y)
        truths.append(th)
        sets.append(r.multivariate_normal(m, C, 500))
    cov = empirical_coverage(np.array(truths), sets, levels)
    np.testing.assert_allclose(cov, np.array(levels)[:, None] * np.ones(D), atol=0.07)
    # over-confident posterior (variance too small) under-covers
    sets_bad = [m_.mean(0) + 0.3 * (m_ - m_.mean(0)) for m_ in sets]
    assert empirical_coverage(np.array(truths), sets_bad, levels)[2].mean() < 0.8
