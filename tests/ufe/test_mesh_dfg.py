"""Tests for the DFG channel mesh generator and morphing."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from ufe.mesh.dfg import (
    MeshInvalidError,
    ObstacleGeometry,
    make_dfg_mesh,
    make_reference_mesh,
)
from ufe.mesh.quality import mesh_stats, triangle_quality

AREA = np.pi * 0.05**2


def _ellipse_resid(mesh, g):
    pts = mesh.points[mesh.vertices_with_tag("obstacle")]
    q = (pts - [g.xc, g.yc]) @ g._rot()
    return np.abs((q[:, 0] / g.a) ** 2 + (q[:, 1] / g.b) ** 2 - 1.0).max()


@pytest.mark.parametrize("level", [0, 1])
def test_reference_valid(level):
    m = make_reference_mesh(level)
    m.validate()
    assert set(m.tag_names) == {"inflow", "outflow", "wall", "obstacle"}
    assert triangle_quality(m).min() > 0.4
    for probe in ([0.15, 0.2], [0.25, 0.2]):
        assert np.min(np.linalg.norm(m.points - probe, axis=1)) < 1e-12
    for name, ok in (("inflow", lambda p: p[:, 0] == 0), ("outflow", lambda p: p[:, 0] == 2.2)):
        assert np.all(ok(m.points[m.vertices_with_tag(name)]))
    w = m.points[m.vertices_with_tag("wall")][:, 1]
    assert np.all((w == 0) | (w == 0.41))
    assert m.curves[m.tag("obstacle")] is not None


def test_determinism_and_cache():
    a, b = make_reference_mesh(0), make_reference_mesh(0)
    assert a is b
    c = make_dfg_mesh(0)
    d = make_dfg_mesh(0)
    assert np.array_equal(c.points, d.points) and np.array_equal(c.triangles, d.triangles)


def test_growth_with_level():
    n = [make_reference_mesh(lv).n_triangles for lv in (0, 1)]
    assert 2000 <= n[0] <= 5000
    assert 2.0 * n[0] < n[1] < 5.0 * n[0]
    assert mesh_stats(make_reference_mesh(0))["n_obstacle_edges"] >= 64


def test_area():
    m = make_reference_mesh(0)
    n = mesh_stats(m)["n_obstacle_edges"]
    # polygon inscribed in circle: area = n/2 r^2 sin(2pi/n)
    poly = 0.5 * n * 0.05**2 * np.sin(2 * np.pi / n)
    assert abs(m.signed_areas().sum() - (2.2 * 0.41 - poly)) < 1e-12
    assert abs(poly - AREA) / AREA < 1e-2


def test_morph_topology_and_boundary():
    ref = make_dfg_mesh(0)
    g = ObstacleGeometry(0.2, 0.17, 0.07, 0.0357, 0.5)
    m = make_dfg_mesh(0, g)
    m.validate()
    assert np.array_equal(m.triangles, ref.triangles)
    assert np.array_equal(m.boundary_edges, ref.boundary_edges)
    assert m.points.shape == ref.points.shape
    assert _ellipse_resid(m, g) < 1e-12
    assert (
        np.abs(
            g.projector(m.points[m.vertices_with_tag("obstacle")])
            - m.points[m.vertices_with_tag("obstacle")]
        ).max()
        < 1e-12
    )
    outer = np.setdiff1d(
        np.concatenate([m.vertices_with_tag(t) for t in ("inflow", "outflow", "wall")]), []
    )
    assert np.array_equal(m.points[outer], ref.points[outer])


def test_projector_circle_and_probe_parametrisation():
    g = ObstacleGeometry()
    p = np.array([[0.3, 0.2], [0.2, 0.1]])
    assert np.allclose(g.projector(p), [[0.25, 0.2], [0.2, 0.15]])
    g2 = ObstacleGeometry(0.2, 0.2, 0.06, 0.04, 0.3)
    m = make_dfg_mesh(0, g2)
    ref = make_dfg_mesh(0)
    i = np.argmin(np.linalg.norm(ref.points - [0.15, 0.2], axis=1))
    assert np.allclose(m.points[i], g2.boundary_point(np.pi))


@pytest.mark.parametrize("level", [0, 1])
def test_box_corners_valid(level):
    for yc, asp, ang in itertools.product([0.15, 0.25], [0.5, 1.0, 2.0], [-np.pi / 4, np.pi / 4]):
        a = np.sqrt(0.0025 / asp) if asp != 1.0 else 0.05
        m = make_dfg_mesh(level, ObstacleGeometry(0.2, yc, a, asp * a if asp != 1 else a, ang))
        m.validate()
    for r, yc in itertools.product([0.035, 0.065], [0.15, 0.25]):
        make_dfg_mesh(level, ObstacleGeometry(0.2, yc, r, r)).validate()


def test_invalid_geometry():
    with pytest.raises(MeshInvalidError):
        make_dfg_mesh(0, ObstacleGeometry(0.2, 0.05, 0.05, 0.05))
    with pytest.raises(MeshInvalidError):
        make_dfg_mesh(0, ObstacleGeometry(0.2, 0.41 - 0.06, 0.065, 0.065))
    with pytest.raises(MeshInvalidError):
        make_dfg_mesh(0, ObstacleGeometry(0.03, 0.2, 0.05, 0.05))
    assert issubclass(MeshInvalidError, ValueError)


def test_morph_timing():
    make_reference_mesh(0)
    g = ObstacleGeometry(0.2, 0.16, 0.0354, 0.0707, 0.7)
    t = time.perf_counter()
    make_dfg_mesh(0, g)
    assert time.perf_counter() - t < 0.5
