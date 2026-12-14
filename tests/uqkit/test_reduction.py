import numpy as np
import scipy.sparse as sp

from uqkit.reduction import WeightedPOD


def _data(n=30, m=12, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((n, 5)) @ rng.standard_normal((5, m)) * np.logspace(0, -1, m)
    F += 0.01 * rng.standard_normal((n, m))
    B = rng.standard_normal((m, m))
    W = B @ B.T + m * np.eye(m)
    return F, W


def test_modes_w_orthonormal_and_error_equals_discarded_eigs():
    F, W = _data()
    for method in ("snapshots", "cholesky"):
        pod = WeightedPOD(W, n_modes=4, method=method).fit(F)
        Phi = pod.modes_
        assert np.allclose(Phi.T @ W @ Phi, np.eye(4), atol=1e-9)
        assert np.isclose(pod.reconstruction_error(F), pod.eigenvalues_[4:].sum(), rtol=1e-8)


def test_matches_euclidean_pod_of_transformed_snapshots():
    F, W = _data()
    L = np.linalg.cholesky(W)
    G = (F - F.mean(0)) @ L  # rows: L^T f
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    for k in (2, 5):
        pod = WeightedPOD(W, n_modes=k).fit(F)
        Gk = (U[:, :k] * s[:k]) @ Vt[:k]
        assert np.isclose(pod.reconstruction_error(F), ((G - Gk) ** 2).sum(), rtol=1e-8)
    assert np.allclose(pod.eigenvalues_[:5], s[:5] ** 2, rtol=1e-8)


def test_sparse_and_identity_weights_and_energy():
    F, W = _data(m=20)
    Ws = sp.diags(np.linspace(0.5, 2, 20)).tocsr()
    a = WeightedPOD(Ws, n_modes=3).fit(F)
    b = WeightedPOD(Ws.toarray(), n_modes=3, method="cholesky").fit(F)
    assert np.isclose(a.reconstruction_error(F), b.reconstruction_error(F), rtol=1e-8)
    e = WeightedPOD(None, energy=0.99).fit(F)
    assert e.explained_energy >= 0.99
    assert e.n_modes_ < 20
    rec = e.inverse_transform(e.transform(F))
    assert rec.shape == F.shape
