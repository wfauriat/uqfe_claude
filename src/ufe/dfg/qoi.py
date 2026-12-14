"""Quantities of interest for the DFG cylinder benchmark: forces, coefficients, probes, wake length.

Forces use the volume (residual) formulation: the test function is the unit vector on all P2 dofs
of the obstacle boundary (zero elsewhere); the weak momentum residual of that test function equals
minus the force exerted by the fluid on the obstacle (John 2004, "Higher order finite element
methods for the incompressible Navier-Stokes equations"; Braack & Richter 2006). With the do-nothing
formulation ``nu grad u : grad v - p div v`` this is exact for the discrete solution and avoids
evaluating stresses on the boundary. A boundary-integral version ``boundary_forces`` is provided for
comparison only.

Coefficients (Schaefer & Turek 1996): ``c = 2 F / (rho U_mean^2 D)`` with rho = 1,
``U_mean = 2 U_max/3`` and the reference diameter ``D = 0.1`` (fixed, also for deformed
obstacles).
Velocity layout: ``[u_x (all P2 dofs), u_y (all P2 dofs)]``; pressure P1 on vertices.
"""

from __future__ import annotations

import numpy as np

from ufe.dfg.case import D_REF
from ufe.fem.assembly import boundary_quadrature
from ufe.fem.evaluate import PointEvaluator
from ufe.fem.quadrature import gauss_legendre_01
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.core import Mesh
from ufe.mesh.dfg import ObstacleGeometry


class ForceEvaluator:
    """Drag and lift (volume form) of the flow on the obstacle tagged ``tag``."""

    def __init__(self, V: P2Space, Q: P1Space, nu: float, tag: str = "obstacle", degree: int = 6):
        self.V, self.Q, self.nu = V, Q, nu
        obs = V.boundary_dofs(tag)
        mask = np.zeros(V.ndofs, dtype=bool)
        mask[obs] = True
        loc = mask[V.dofs]  # (nt, 6)
        self.sub = np.flatnonzero(loc.any(axis=1))
        m = loc[self.sub].astype(float)
        q = V.quad(degree)
        self.wdet = q.wdet[self.sub]
        g = q.g2[self.sub]  # (ns, nq, 6, 2)
        self.g = g
        self.psi = m @ q.phi2.T  # (ns, nq)
        self.gpsi = np.einsum("ti,tqia->tqa", m, g)
        self.phi2 = q.phi2
        self.phi1 = q.phi1
        self.d2 = V.dofs[self.sub]
        self.d1 = Q.dofs[self.sub]

    def _local(self, u: np.ndarray) -> np.ndarray:
        return u.reshape(2, self.V.ndofs)[:, self.d2]  # (2, ns, 6)

    def forces(
        self, u: np.ndarray, p: np.ndarray, dudt: np.ndarray | None = None
    ) -> tuple[float, float]:
        """(F_D, F_L) exerted by the fluid on the obstacle; ``dudt`` adds the inertia term."""
        ul = self._local(u)
        uq = np.einsum("cti,qi->ctq", ul, self.phi2)
        gu = np.einsum("cti,tqib->ctqb", ul, self.g)  # d_b u_a
        conv = np.einsum("btq,atqb->atq", uq, gu)
        pq = p[self.d1] @ self.phi1.T
        res = self.nu * np.einsum("atqb,tqb->atq", gu, self.gpsi) + conv * self.psi[None]
        res = res - pq[None] * np.moveaxis(self.gpsi, -1, 0)
        if dudt is not None:
            res = res + self._local_dudt(dudt)
        r = np.einsum("tq,atq->a", self.wdet, res)
        return float(-r[0]), float(-r[1])

    def _local_dudt(self, dudt: np.ndarray) -> np.ndarray:
        dl = self._local(dudt)
        return np.einsum("cti,qi->ctq", dl, self.phi2) * self.psi[None]


def coefficients(F_D: float, F_L: float, U_mean: float, D: float = D_REF) -> tuple[float, float]:
    """(C_D, C_L) = 2 F / (U_mean^2 D) with unit density."""
    s = 2.0 / (U_mean**2 * D)
    return s * F_D, s * F_L


def _axis_points(geometry: ObstacleGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Boundary points of the obstacle on the horizontal line through its centre: (front, rear)."""
    g = geometry
    th = g.angle
    t0 = np.arctan2(-g.a * np.sin(th), g.b * np.cos(th))
    pts = g.boundary_point(np.array([t0, t0 + np.pi]))
    order = np.argsort(pts[:, 0])
    return pts[order[0]], pts[order[1]]


def probe_vertices(mesh: Mesh, geometry: ObstacleGeometry) -> tuple[int, int]:
    """Obstacle vertices nearest to the front and rear axis points (ids of mesh vertices)."""
    front, rear = _axis_points(geometry)
    ov = mesh.vertices_with_tag("obstacle")
    out = []
    for pt in (front, rear):
        out.append(int(ov[np.argmin(np.linalg.norm(mesh.points[ov] - pt, axis=1))]))
    return out[0], out[1]


def pressure_difference(mesh: Mesh, geometry: ObstacleGeometry, p: np.ndarray) -> float:
    """p(front) - p(rear) at the axis probes (nearest obstacle vertices; exact for the circle)."""
    f, r = probe_vertices(mesh, geometry)
    return float(p[f] - p[r])


def recirculation_length(
    V: P2Space, u: np.ndarray, geometry: ObstacleGeometry, length: float = 1.0, n: int = 4001
) -> float:
    """Wake length L_a: distance from the rear axis point to the sign change of u_x on y = yc.

    Returns 0 if there is no reverse flow; if it reaches ``length`` the cap is returned.
    """
    _, rear = _axis_points(geometry)
    x = np.linspace(rear[0], min(rear[0] + length, 2.19), n)
    pts = np.column_stack([x, np.full(n, rear[1])])
    ux = PointEvaluator(V, pts).values(u[: V.ndofs])
    ok = np.isfinite(ux)
    x, ux = x[ok], ux[ok]
    neg = np.flatnonzero(ux < -1e-9)
    if neg.size == 0:
        return 0.0
    after = np.flatnonzero((ux >= 0.0) & (np.arange(ux.size) > neg[0]))
    if after.size == 0:
        return float(x[-1] - rear[0])
    j = after[0]
    xs = x[j - 1] + (x[j] - x[j - 1]) * (-ux[j - 1]) / (ux[j] - ux[j - 1])
    return float(xs - rear[0])


def boundary_forces(
    V: P2Space, Q: P1Space, nu: float, u: np.ndarray, p: np.ndarray, tag: str = "obstacle"
) -> tuple[float, float]:
    """Boundary-integral force ``-int (nu (grad u + grad u^T) - p I) n_f ds`` (comparison only).

    ``n_f`` is the normal pointing out of the fluid (into the obstacle). Gradients are taken from
    the owner element at the edge quadrature points.
    """
    bq = boundary_quadrature(V, tag, 5)
    G = V.geom
    mesh = V.mesh
    verts = mesh.edges_with_tag(tag)
    eid = G.edge_index(verts)
    flat = G.tri_edges.ravel()
    order = np.argsort(flat, kind="stable")
    pos = order[np.searchsorted(flat[order], eid)]
    el, k = pos // 3, pos % 3
    tri = mesh.triangles
    a = G.edges[eid, 0]
    s, _ = gauss_legendre_01(5)
    first_is_a = tri[el, (k + 1) % 3] == a
    sp = np.where(first_is_a[:, None], s[None, :], 1.0 - s[None, :])  # (nb, nq)
    lam = np.zeros(sp.shape + (3,))
    rows = np.arange(el.size)[:, None]
    qq = np.arange(s.size)[None, :]
    lam[rows, qq, ((k + 1) % 3)[:, None]] = 1.0 - sp
    lam[rows, qq, ((k + 2) % 3)[:, None]] = sp
    ref = lam[..., [1, 2]]  # (nb, nq, 2)
    from ufe.fem import basis

    dref = basis.p2_ref_grads(ref.reshape(-1, 2)).reshape(el.size, s.size, 6, 2)
    J = np.einsum("bia,bqic->bqac", G.geometry[el], dref)  # J[a,c] = dx_a / dxi_c
    gphys = np.einsum("bqci,bqnc->bqni", np.linalg.inv(J), dref)  # (nb,nq,6,2)
    ul = u.reshape(2, V.ndofs)[:, V.dofs[el]]  # (2, nb, 6)
    gu = np.einsum("cbn,bqni->bqci", ul, gphys)  # d_i u_c
    pq = np.einsum("bqk,bk->bq", lam, p[Q.dofs[el]])
    n = bq.normal
    sig_n = nu * (np.einsum("bqci,bqi->bqc", gu, n) + np.einsum("bqic,bqi->bqc", gu, n))
    sig_n = sig_n - pq[..., None] * n
    f = -np.einsum("bq,bqc->c", bq.wds, sig_n)
    return float(f[0]), float(f[1])
