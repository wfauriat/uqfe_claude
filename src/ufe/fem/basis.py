"""P1 and P2 Lagrange bases on the reference triangle (vertices (0,0), (1,0), (0,1)).

Local P2 node order: vertices 0, 1, 2, then edge midpoints 3, 4, 5 where local edge k is the edge
*opposite* vertex k (midpoint of vertices (k+1)%3 and (k+2)%3). Barycentric coordinates are
l0 = 1 - x - y, l1 = x, l2 = y.
"""

from __future__ import annotations

import numpy as np

_DL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # gradients of l0, l1, l2


def barycentric(pts: np.ndarray) -> np.ndarray:
    """(nq, 3) barycentric coordinates of reference points."""
    pts = np.atleast_2d(pts)
    return np.column_stack([1.0 - pts[:, 0] - pts[:, 1], pts[:, 0], pts[:, 1]])


def p1_values(pts: np.ndarray) -> np.ndarray:
    return barycentric(pts)


def p1_ref_grads(pts: np.ndarray) -> np.ndarray:
    """(nq, 3, 2) reference gradients of P1 basis functions (constant)."""
    return np.broadcast_to(_DL, (np.atleast_2d(pts).shape[0], 3, 2)).copy()


def p2_values(pts: np.ndarray) -> np.ndarray:
    """(nq, 6) values of the P2 basis."""
    lam = barycentric(pts)
    out = np.empty((lam.shape[0], 6))
    out[:, :3] = lam * (2.0 * lam - 1.0)
    for k in range(3):
        out[:, 3 + k] = 4.0 * lam[:, (k + 1) % 3] * lam[:, (k + 2) % 3]
    return out


def p2_ref_grads(pts: np.ndarray) -> np.ndarray:
    """(nq, 6, 2) reference gradients of the P2 basis."""
    lam = barycentric(pts)
    g = np.empty((lam.shape[0], 6, 2))
    for i in range(3):
        g[:, i] = (4.0 * lam[:, i] - 1.0)[:, None] * _DL[i]
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        g[:, 3 + k] = 4.0 * (lam[:, b, None] * _DL[a] + lam[:, a, None] * _DL[b])
    return g
