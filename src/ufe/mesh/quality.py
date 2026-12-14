"""Triangle quality measures and mesh statistics.

Quality q = 4*sqrt(3)*A / (l1^2 + l2^2 + l3^2) is 1 for an equilateral triangle and tends to 0 for
degenerate ones (Bank & Smith 1997 mean-ratio style measure).
"""

from __future__ import annotations

import numpy as np

from ufe.mesh.core import Mesh


def _edge_vectors(mesh: Mesh) -> np.ndarray:
    p = mesh.points[mesh.triangles]
    return np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], axis=1)


def triangle_quality(mesh: Mesh) -> np.ndarray:
    """Normalised quality 4*sqrt(3)*A/sum(l^2) of every triangle (signed: negative if inverted)."""
    e = _edge_vectors(mesh)
    s = np.sum(e**2, axis=(1, 2))
    return 4.0 * np.sqrt(3.0) * mesh.signed_areas() / s


def triangle_min_angle(mesh: Mesh) -> np.ndarray:
    """Smallest interior angle (radians) of every triangle."""
    e = _edge_vectors(mesh)
    ln = np.linalg.norm(e, axis=2)
    angs = []
    for i in range(3):
        a, b, c = ln[:, i], ln[:, (i + 1) % 3], ln[:, (i + 2) % 3]
        cosang = (a**2 + b**2 - c**2) / (2 * a * b)
        angs.append(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return np.min(np.stack(angs, axis=1), axis=1)


def edge_lengths(mesh: Mesh) -> np.ndarray:
    """Lengths of all unique mesh edges."""
    e = np.sort(mesh.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e = np.unique(e, axis=0)
    return np.linalg.norm(mesh.points[e[:, 0]] - mesh.points[e[:, 1]], axis=1)


def mesh_stats(mesh: Mesh) -> dict[str, float]:
    """Summary statistics: sizes, quality, minimum angle, edge-length range, total area."""
    q = triangle_quality(mesh)
    ang = np.degrees(triangle_min_angle(mesh))
    h = edge_lengths(mesh)
    stats: dict[str, float] = {
        "n_vertices": mesh.n_vertices,
        "n_triangles": mesh.n_triangles,
        "min_quality": float(q.min()),
        "mean_quality": float(q.mean()),
        "min_angle_deg": float(ang.min()),
        "h_min": float(h.min()),
        "h_max": float(h.max()),
        "h_mean": float(h.mean()),
        "area": float(mesh.signed_areas().sum()),
    }
    if "obstacle" in mesh.tag_names:
        eo = mesh.edges_with_tag("obstacle")
        stats["n_obstacle_edges"] = int(eo.shape[0])
        stats["h_obstacle"] = float(
            np.linalg.norm(mesh.points[eo[:, 0]] - mesh.points[eo[:, 1]], axis=1).mean()
        )
    return stats
