"""Manufactured-solution convergence studies shared by the tests and ``scripts/verify_fem.py``.

Each study returns a list of rows ``dict(n, h, <errors>)``; ``observed_orders`` gives the rates
``log(e_k / e_{k+1}) / log(h_k / h_{k+1})``.
"""

from __future__ import annotations

import numpy as np

from ufe.fem import norms
from ufe.fem.poisson import solve_poisson
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.simple import disk, unit_square
from ufe.ns.stokes import solve_stokes

PI = np.pi


def observed_orders(h: list[float], e: list[float]) -> list[float]:
    h, e = np.asarray(h), np.asarray(e)
    return list(np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:]))


def mesh_h(mesh) -> float:
    """Maximum straight edge length."""
    p = mesh.points[mesh.triangles]
    d = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]])
    return float(np.linalg.norm(d, axis=-1).max())


# --- Poisson on the unit square: u = exp(x) sin(pi y) ------------------------------------------
def _u_sq(x, y):
    return np.exp(x) * np.sin(PI * y)


def _g_sq(x, y):
    return (np.exp(x) * np.sin(PI * y), PI * np.exp(x) * np.cos(PI * y))


def _f_sq(x, y):
    return (PI**2 - 1.0) * np.exp(x) * np.sin(PI * y)


def poisson_square(levels=(4, 8, 16, 32), degree: int = 2) -> list[dict]:
    rows = []
    for n in levels:
        m = unit_square(n)
        V = P2Space(m) if degree == 2 else P1Space(m)
        u = solve_poisson(V, _f_sq, _u_sq)
        rows.append(
            dict(
                n=n,
                h=mesh_h(m),
                l2=norms.l2_error(V, u, _u_sq),
                h1=norms.h1_seminorm_error(V, u, lambda x, y: np.stack(_g_sq(x, y), axis=-1)),
            )
        )
    return rows


# --- Stokes on the unit square -----------------------------------------------------------------
def stokes_exact_u(x, y):
    return np.sin(PI * x) * np.cos(PI * y), -np.cos(PI * x) * np.sin(PI * y)


def stokes_exact_p(x, y):
    return np.cos(PI * x) * np.cos(PI * y)


def stokes_f(x, y, nu: float = 1.0):
    ux, uy = stokes_exact_u(x, y)
    return (
        2 * PI**2 * nu * ux - PI * np.sin(PI * x) * np.cos(PI * y),
        2 * PI**2 * nu * uy - PI * np.cos(PI * x) * np.sin(PI * y),
    )


def _grad_u_comp(c):
    def g(x, y):
        if c == 0:
            return np.stack(
                [PI * np.cos(PI * x) * np.cos(PI * y), -PI * np.sin(PI * x) * np.sin(PI * y)],
                axis=-1,
            )
        return np.stack(
            [PI * np.sin(PI * x) * np.sin(PI * y), -PI * np.cos(PI * x) * np.cos(PI * y)], axis=-1
        )

    return g


def stokes_square(levels=(4, 8, 16, 32), nu: float = 1.0) -> list[dict]:
    rows = []
    for n in levels:
        m = unit_square(n)
        sol = solve_stokes(
            m, nu, {t: stokes_exact_u for t in m.tag_names}, f=lambda x, y: stokes_f(x, y, nu)
        )
        V, Q = sol.V, sol.Q
        e_l2 = np.hypot(
            norms.l2_error(V, sol.ux, lambda x, y: stokes_exact_u(x, y)[0]),
            norms.l2_error(V, sol.uy, lambda x, y: stokes_exact_u(x, y)[1]),
        )
        e_h1 = np.hypot(
            norms.h1_seminorm_error(V, sol.ux, _grad_u_comp(0)),
            norms.h1_seminorm_error(V, sol.uy, _grad_u_comp(1)),
        )
        rows.append(
            dict(
                n=n,
                h=mesh_h(m),
                u_l2=e_l2,
                u_h1=e_h1,
                p_l2=norms.l2_error(Q, sol.p, stokes_exact_p),
            )
        )
    return rows


# --- Poisson on the disk: u = (1 - r^2)(1 + x) vanishes on the circle, f = 4 + 8x ---------------
# Homogeneous data on the *true* circle: a straight-sided mesh imposes u = 0 on the chords, a
# geometry error of O(h^2) that limits the L2 order to ~2; isoparametric P2 restores 3.
def _u_dk(x, y):
    return (1.0 - x**2 - y**2) * (1.0 + x)


def _g_dk(x, y):
    return np.stack([(1.0 - x**2 - y**2) - 2 * x * (1 + x), -2 * y * (1 + x)], axis=-1)


def poisson_disk(levels=(2, 4, 8, 16), curved: bool = True) -> list[dict]:
    rows = []
    for n in levels:
        m = disk(n)
        V = P2Space(m, curved=curved)
        u = solve_poisson(V, lambda x, y: 4.0 + 8.0 * x, lambda x, y: 0.0 * x)
        rows.append(
            dict(
                n=n,
                h=mesh_h(m),
                l2=norms.l2_error(V, u, _u_dk),
                h1=norms.h1_seminorm_error(V, u, _g_dk),
            )
        )
    return rows


def disk_area(levels=(2, 4, 8, 16), curved: bool = True) -> list[dict]:
    from ufe.fem import assembly

    rows = []
    for n in levels:
        m = disk(n)
        V = P2Space(m, curved=curved)
        area = float(assembly.mass(V).sum())
        rows.append(dict(n=n, h=mesh_h(m), err=abs(area - PI)))
    return rows
