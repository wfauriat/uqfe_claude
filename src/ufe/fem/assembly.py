"""Vectorised finite-element assembly (no Python loops over elements).

Sign convention: the discrete divergence is ``B = -int q div(u)`` (rows: P1 pressure, columns:
[P2 u_x dofs, P2 u_y dofs]); then ``B^T p = -int p div(v)`` is the pressure term of the Stokes
momentum equation and the saddle-point system is the symmetric ``[[A, B^T], [B, 0]]``.

Convection: ``C(w)[i, j] = int (w . grad phi_j) phi_i`` (row = test, column = trial) and the Newton
(linearisation) term ``N(w)[(a,i),(b,j)] = int phi_j d_b w_a phi_i`` (2x2 block, row component a,
column component b), so that ``C(w) u + N(w) u`` linearises ``(u . grad) u`` at ``w``.

All local matrices are summed into CSR through a ``Pattern`` that precomputes the sparsity
structure once (``np.bincount`` over COO -> CSR positions), reused at every call.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ufe.fem.quadrature import gauss_legendre_01
from ufe.fem.space import P1Space, P2Space

Space = P1Space | P2Space


class Pattern:
    """Reusable COO -> CSR summation map for local matrices of shape (nt, nlocV, nlocW)."""

    def __init__(self, V: Space, W: Space):
        rows = np.broadcast_to(V.dofs[:, :, None], (V.dofs.shape[0], V.nloc, W.nloc)).ravel()
        cols = np.broadcast_to(W.dofs[:, None, :], (V.dofs.shape[0], V.nloc, W.nloc)).ravel()
        keys = rows.astype(np.int64) * W.ndofs + cols
        uniq, self.inv = np.unique(keys, return_inverse=True)
        self.indices = (uniq % W.ndofs).astype(np.int32)
        r = uniq // W.ndofs
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=V.ndofs))]).astype(
            np.int32
        )
        self.shape = (V.ndofs, W.ndofs)
        self.nnz = uniq.size

    def assemble(self, local: np.ndarray) -> sp.csr_matrix:
        data = np.bincount(self.inv, weights=local.ravel(), minlength=self.nnz)
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape)


_PATTERNS: dict[tuple[int, int], tuple[Space, Space, Pattern]] = {}


def pattern(V: Space, W: Space) -> Pattern:
    """Cached ``Pattern`` for the pair (V, W) (kept alive together with the spaces)."""
    key = (id(V), id(W))
    hit = _PATTERNS.get(key)
    if hit is None or hit[0] is not V or hit[1] is not W:
        if len(_PATTERNS) > 64:
            _PATTERNS.clear()
        hit = (V, W, Pattern(V, W))
        _PATTERNS[key] = hit
    return hit[2]


def mass(V: Space, W: Space | None = None, degree: int = 8) -> sp.csr_matrix:
    """Mass matrix ``int phi_i psi_j`` (rows V, columns W; W defaults to V)."""
    W = V if W is None else W
    q = V.quad(degree)
    local = np.matmul(V.phi(q).T, q.wdet[:, :, None] * W.phi(q)[None])
    return pattern(V, W).assemble(local)


def stiffness(V: Space, coef: float = 1.0, degree: int = 6) -> sp.csr_matrix:
    """Laplacian ``coef * int grad phi_i . grad phi_j``."""
    q = V.quad(degree)
    g = V.grad(q)
    nt, nq, nl, _ = g.shape
    gt = g.transpose(0, 2, 1, 3).reshape(nt, nl, nq * 2)
    w = np.repeat(q.wdet, 2, axis=1)[:, None, :]
    local = coef * np.matmul(gt * w, gt.transpose(0, 2, 1))
    return pattern(V, V).assemble(local)


def divergence(V2: P2Space, Q: P1Space, degree: int = 6) -> sp.csr_matrix:
    """``B = [Bx, By]`` with ``Bx[i, j] = -int psi_i d_x phi_j`` (see module docstring)."""
    q = V2.quad(degree)
    g = V2.grad(q)
    psiT = Q.phi(q).T
    pat = pattern(Q, V2)
    bx = pat.assemble(-np.matmul(psiT, q.wdet[:, :, None] * g[..., 0]))
    by = pat.assemble(-np.matmul(psiT, q.wdet[:, :, None] * g[..., 1]))
    return sp.hstack([bx, by], format="csr")


def load(
    V: Space, f: Callable[[np.ndarray, np.ndarray], np.ndarray], degree: int = 8
) -> np.ndarray:
    """Load vector ``int f phi_i`` for a callable f(x, y)."""
    q = V.quad(degree)
    fv = np.asarray(f(q.x[..., 0], q.x[..., 1]), dtype=float) * np.ones(q.wdet.shape)
    local = np.einsum("tq,tq,qi->ti", q.wdet, fv, V.phi(q))
    return np.bincount(V.dofs.ravel(), weights=local.ravel(), minlength=V.ndofs)


class ConvectionAssembler:
    """Fast convection / Newton assembly for P2 vector fields, pattern and geometry reused.

    ``w`` is a stacked vector ``[w_x (N), w_y (N)]`` of P2 dofs.
    """

    def __init__(self, V: P2Space, degree: int = 6):
        self.V = V
        self.q = V.quad(degree)
        self.q.g2  # noqa: B018 - force lazy gradient computation once
        self.pat = pattern(V, V)
        self.N = V.ndofs
        self._wphi = self.q.wdet[:, :, None] * self.q.phi2[None]  # (nt, nq, 6)
        self._phiT = self.q.phi2.T

    def _wq(self, w: np.ndarray) -> np.ndarray:
        wl = w.reshape(2, self.N)[:, self.V.dofs]  # (2, nt, 6)
        return np.einsum("qi,cti->tqc", self.q.phi2, wl)

    def convection(self, w: np.ndarray) -> sp.csr_matrix:
        """Scalar convection matrix ``C(w)[i, j] = int (w . grad phi_j) phi_i``."""
        wq = self._wq(w)  # (nt, nq, 2)
        adv = np.einsum("tqc,tqjc->tqj", wq, self.q.g2)
        local = np.matmul(self._phiT, self.q.wdet[:, :, None] * adv)
        return self.pat.assemble(local)

    def newton(self, w: np.ndarray) -> sp.csr_matrix:
        """2x2 block Newton term ``N[(a,i),(b,j)] = int phi_j d_b w_a phi_i`` (size 2N x 2N)."""
        wl = w.reshape(2, self.N)[:, self.V.dofs]  # (2, nt, 6)
        gw = np.einsum("cti,tqib->tqcb", wl, self.q.g2)  # (nt, nq, a, b) = d_b w_a
        blocks = [[None, None], [None, None]]
        for a in range(2):
            for b in range(2):
                wa = self.q.wdet * gw[:, :, a, b]
                local = np.matmul(self._phiT, wa[:, :, None] * self.q.phi2[None])
                blocks[a][b] = self.pat.assemble(local)
        return sp.bmat(blocks, format="csr")

    def convection_vector(self, w: np.ndarray) -> sp.csr_matrix:
        """Block-diagonal ``diag(C(w), C(w))`` acting on stacked velocity vectors."""
        c = self.convection(w)
        return sp.block_diag([c, c], format="csr")


def convection(V: P2Space, w: np.ndarray, degree: int = 6) -> sp.csr_matrix:
    return ConvectionAssembler(V, degree).convection(w)


def newton_term(V: P2Space, w: np.ndarray, degree: int = 6) -> sp.csr_matrix:
    return ConvectionAssembler(V, degree).newton(w)


# ----------------------------------------------------------------------------------------------
# Boundary integrals


@dataclass
class BoundaryQuad:
    """Quadrature on boundary edges of a tag, on the quadratic edge map.

    ``dofs2 (nb,3)``: P2 dofs (vertex a, vertex b, edge); ``dofs1 (nb,2)``: P1 dofs (a, b);
    ``x (nb,nq,2)``, outward unit ``normal (nb,nq,2)``, ``wds (nb,nq)`` (weight * arclength
    element), ``N2 (nq,3)`` and ``N1 (nq,2)`` edge-restricted basis values.
    """

    dofs2: np.ndarray
    dofs1: np.ndarray
    x: np.ndarray
    normal: np.ndarray
    wds: np.ndarray
    N2: np.ndarray
    N1: np.ndarray


def boundary_quadrature(V: Space, tags: str | Sequence[str], n: int = 5) -> BoundaryQuad:
    G = V.geom
    mesh = G.mesh
    names = [tags] if isinstance(tags, str) else list(tags)
    verts = np.concatenate([mesh.edges_with_tag(t) for t in names])
    eid = G.edge_index(verts)
    # owner element of each edge (any triangle containing it) for the outward-normal test
    flat = G.tri_edges.ravel()
    order = np.argsort(flat, kind="stable")
    first = order[np.searchsorted(flat[order], eid)] // 3
    a, b = G.edges[eid, 0], G.edges[eid, 1]
    m = mesh.n_vertices + eid
    s, ws = gauss_legendre_01(n)
    N2 = np.column_stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)])
    dN2 = np.column_stack([-3 + 4 * s, 4 * s - 1, 4 - 8 * s])
    X = G.nodes[np.column_stack([a, b, m])]  # (nb, 3, 2)
    x = np.einsum("qi,bic->bqc", N2, X)
    t = np.einsum("qi,bic->bqc", dN2, X)
    tl = np.linalg.norm(t, axis=-1)
    nrm = np.stack([t[..., 1], -t[..., 0]], axis=-1) / tl[..., None]
    cen = G.nodes[G.dofs[first, :3]].mean(axis=1)  # (nb, 2)
    flip = np.sum(nrm * (x - cen[:, None, :]), axis=-1) < 0
    nrm = np.where(flip[..., None], -nrm, nrm)
    return BoundaryQuad(
        dofs2=np.column_stack([a, b, m]),
        dofs1=np.column_stack([a, b]),
        x=x,
        normal=nrm,
        wds=tl * ws[None, :],
        N2=N2,
        N1=np.column_stack([1 - s, s]),
    )


def assemble_boundary_mass(V: Space, tags: str | Sequence[str], n: int = 5) -> sp.csr_matrix:
    """``int_Gamma phi_i phi_j ds`` on the boundary tag(s) (size ndofs x ndofs)."""
    bq = boundary_quadrature(V, tags, n)
    N, dofs = (bq.N2, bq.dofs2) if V.degree == 2 else (bq.N1, bq.dofs1)
    local = np.einsum("bq,qi,qj->bij", bq.wds, N, N)
    rows = np.broadcast_to(dofs[:, :, None], local.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], local.shape).ravel()
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(V.ndofs, V.ndofs))


def assemble_boundary_load(
    V: Space,
    tags: str | Sequence[str],
    g: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n: int = 5,
) -> np.ndarray:
    """``int_Gamma g phi_i ds`` for a callable g(x, y) on the boundary tag(s)."""
    bq = boundary_quadrature(V, tags, n)
    N, dofs = (bq.N2, bq.dofs2) if V.degree == 2 else (bq.N1, bq.dofs1)
    gv = np.asarray(g(bq.x[..., 0], bq.x[..., 1]), dtype=float) * np.ones(bq.wds.shape)
    local = np.einsum("bq,bq,qi->bi", bq.wds, gv, N)
    return np.bincount(dofs.ravel(), weights=local.ravel(), minlength=V.ndofs)


# ----------------------------------------------------------------------------------------------
# Dirichlet conditions


@dataclass
class DirichletSystem:
    """Eliminated system ``K_ff x_f = rhs_f - K_fd g`` with expansion back to the full vector."""

    K: sp.csr_matrix
    rhs: np.ndarray
    free: np.ndarray
    full_values: np.ndarray  # length n; prescribed values at constrained dofs, 0 elsewhere

    def expand(self, x_free: np.ndarray) -> np.ndarray:
        x = self.full_values.copy()
        x[self.free] = x_free
        return x


def apply_dirichlet(
    K: sp.spmatrix, rhs: np.ndarray, dofs: np.ndarray, values: np.ndarray
) -> DirichletSystem:
    """Lift and eliminate Dirichlet dofs of a (saddle-point) system.

    ``dofs`` are indices into the full vector (e.g. ``[u_x, u_y, p]`` stacked); later duplicates
    override earlier ones. Works for the block system ``[[A, B^T], [B, 0]]`` as is.
    """
    n = K.shape[0]
    g = np.zeros(n)
    mask = np.zeros(n, dtype=bool)
    g[dofs] = values
    mask[dofs] = True
    free = np.flatnonzero(~mask)
    Kc = K.tocsr()
    rhs_f = rhs[free] - Kc[free][:, np.flatnonzero(mask)] @ g[mask]
    return DirichletSystem(Kc[free][:, free].tocsc(), rhs_f, free, g)
