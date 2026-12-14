"""Headless tests of results extraction and field/force plots (no Qt, Agg, no solver runs)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from uqfe_workbench.services import case, results  # noqa: E402
from uqfe_workbench.services.plotting import fields, forces  # noqa: E402

GEO = {"xc": 0.2, "yc": 0.2, "a": 0.05, "b": 0.05, "angle": 0.0}


@pytest.fixture(scope="module")
def spaces0():
    return results.spaces(0, GEO)


def _record(spaces, scalars=None, mode="steady", extra_fields=None):
    V, Q = spaces
    x, y = V.nodes[:, 0], V.nodes[:, 1]
    flds = {"u_x": y * (0.41 - y), "u_y": 0.1 * np.sin(3 * x), "p": Q.nodes[:, 0] * -1.0}
    flds.update(extra_fields or {})
    cfg = case.DFGConfig(mode=mode, U_max=0.3 if mode == "steady" else 1.5).to_dict()
    return case.RunRecord(cfg, "abc", 0, scalars or {}, flds, {}, {}, 0, mode, {})


def test_refined_triangulation_reproduces_nodal_values(spaces0):
    V, Q = spaces0
    rt = results.refined_triangulation(0, GEO)
    assert rt.triangles.shape[0] == 4 * V.mesh.n_triangles
    assert rt.x.shape[0] == V.ndofs and np.allclose(rt.nodes, V.nodes)
    tri = rt.triangulation()
    # P2 data: evaluated through the matplotlib interpolant at the nodes -> the nodal values
    vals = np.sin(5 * V.nodes[:, 0]) + V.nodes[:, 1] ** 2
    used = np.unique(rt.triangles)
    assert used.size == V.ndofs  # every P2 node is a corner of a sub-triangle
    from matplotlib.tri import LinearTriInterpolator

    f = LinearTriInterpolator(tri, rt.to_nodes(vals, "P2"))
    got = f(V.nodes[:, 0], V.nodes[:, 1])
    assert np.nanmax(np.abs(np.asarray(got) - vals)) < 1e-9
    # P1 data: vertex values kept, edge nodes = mean of the end vertices
    p1 = Q.nodes[:, 0] + 3 * Q.nodes[:, 1]
    full = rt.to_nodes(p1, "P1")
    assert np.allclose(full[: V.mesh.n_vertices], p1)
    e = V.edges
    assert np.allclose(full[V.mesh.n_vertices :], 0.5 * (p1[e[:, 0]] + p1[e[:, 1]]))
    with pytest.raises(ValueError):
        rt.to_nodes(p1[:-1], "P1")


def test_refined_triangulation_obstacle_masked_and_orientation(spaces0):
    rt = results.refined_triangulation(0, GEO)
    tri = rt.triangulation()
    cx = rt.x[rt.triangles].mean(axis=1)
    cy = rt.y[rt.triangles].mean(axis=1)
    assert not rt.inside_obstacle(cx, cy).any()  # no sub-triangle inside the obstacle
    assert tri.get_trifinder()(0.2, 0.2) == -1  # the obstacle centre is not covered
    assert tri.get_trifinder()(0.5, 0.2) >= 0
    p = rt.nodes[rt.triangles]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    assert (area > 0).all()  # counter-clockwise, no degenerate sub-triangle
    # the refined mesh covers the same area as the P2 (curved) domain up to the sliver effect
    assert area.sum() == pytest.approx(2.2 * 0.41 - np.pi * 0.05**2, rel=2e-3)


def test_vorticity_of_solid_body_rotation_is_two_omega(spaces0):
    V, _ = spaces0
    omega = 1.7
    ux = -omega * (V.nodes[:, 1] - 0.2)
    uy = omega * (V.nodes[:, 0] - 0.2)
    w = results.compute_vorticity(0, GEO, ux, uy)
    assert np.allclose(w, 2 * omega, atol=1e-9)


def test_field_access_aliases_and_derived(spaces0):
    rec = _record(spaces0)
    assert results.field_names(rec)[:3] == ["speed", "u_x", "u_y"]
    assert "vorticity" in results.field_names(rec)
    sp = results.get_field(rec, "speed")
    assert np.allclose(sp, np.hypot(rec.fields["u_x"], rec.fields["u_y"]))
    assert results.get_field(rec, "vorticity").shape[0] == spaces0[1].ndofs
    # unsteady record: steady names alias to the mean fields
    V, Q = spaces0
    urec = _record(
        spaces0,
        mode="unsteady",
        extra_fields={
            "u_x_mean": rec.fields["u_x"], "u_y_mean": rec.fields["u_y"], "p_mean": rec.fields["p"],
            "u_rms": 0 * V.nodes[:, 0],
        },
    )  # fmt: skip
    urec.fields = {k: v for k, v in urec.fields.items() if k not in ("u_x", "u_y", "p")}
    assert np.allclose(results.get_field(urec, "u_x"), rec.fields["u_x"])
    assert "u_rms" in results.field_names(urec)
    with pytest.raises(KeyError):
        results.get_field(rec, "nope")


def test_line_profile_and_streamline_grid(spaces0):
    V, _ = spaces0
    rec = _record(spaces0)
    s, v = results.line_profile(rec, "u_x", (1.0, 0.05), (1.0, 0.36), 31)
    ref = 0.05 + s
    assert np.allclose(v, ref * (0.41 - ref), atol=1e-9)
    s2, v2 = results.line_profile(rec, "u_x", (0.05, 0.2), (0.4, 0.2), 71)  # crosses obstacle
    assert np.isnan(v2).any() and np.isfinite(v2).any()
    g = results.streamline_grid(rec, 60, 20)
    assert g["u"].shape == (20, 60)
    X, Y = np.meshgrid(g["x"], g["y"])
    inside = (X - 0.2) ** 2 + (Y - 0.2) ** 2 < 0.05**2
    assert np.isnan(g["u"][inside]).all()
    assert np.isfinite(g["u"][~inside]).mean() > 0.95


def test_qoi_table_reference_intervals(spaces0):
    ok = _record(spaces0, {"C_D": 5.58, "C_L": 0.0106, "dp": 0.1175, "L_a": 0.0845, "Re": 20.0})
    rows = {r["name"]: r for r in results.qoi_table(ok)}
    assert [r["name"] for r in results.qoi_table(ok)][:4] == ["C_D", "C_L", "dp", "L_a"]
    assert all(rows[k]["ok"] for k in ("C_D", "C_L", "dp", "L_a")) and rows["Re"]["ok"] is None
    bad = _record(spaces0, {"C_D": 5.9})
    assert results.qoi_table(bad)[0]["ok"] is False
    other = _record(spaces0, {"C_D": 5.58})
    other.config["nu"] = 2e-3  # not a DFG preset: no reference
    assert results.qoi_table(other)[0]["ok"] is None
    ok.status = 5
    assert results.qoi_table(ok) == []


def _png(fig: Figure) -> int:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=40)
    return buf.tell()


def test_plot_field_variants_render(spaces0):
    rec = _record(spaces0)
    rt, vals = results.field_on_mesh(rec, "vorticity")
    prev = case.preview_geometry({"U_max": 0.3}, 0)
    fig = Figure()
    out = fields.plot_field(fig, rt, vals, cmap="RdBu_r", symmetric=True, isolines=6,
                            mesh_overlay=True, zoom="near obstacle",
                            obstacle_outline=prev.outline,
                            streamlines=results.streamline_grid(rec, 60, 20))  # fmt: skip
    assert out is fig and len(fig.axes) == 2  # map + colour bar
    ax = fig.axes[0]
    assert ax.get_xlim() == pytest.approx((0.0, 0.75))
    assert _png(fig) > 1000
    fields.plot_field(
        fig, rt.triangulation(), results.get_field(rec, "speed")[: rt.x.size] * 0 + 1.0
    )
    assert _png(fig) > 1000  # constant field and a plain Triangulation also work


def test_plot_geometry_profile_forces(spaces0):
    prev = case.preview_geometry({"U_max": 0.3, "yc": 0.2}, 0)
    fig = Figure()
    fields.plot_geometry_preview(fig, prev, show_mesh=True)
    assert len(fig.axes) == 2 and _png(fig) > 1000
    bad = case.preview_geometry({"U_max": 0.3, "yc": 0.06}, 0)
    assert not bad.valid and bad.message
    fields.plot_geometry_preview(fig, bad)
    assert _png(fig) > 1000
    s = np.linspace(0, 1, 50)
    fields.plot_line_profile(fig, s, np.sin(s), label="u_x", marks={"L_a": 0.3})
    assert _png(fig) > 1000
    t = np.linspace(0, 20, 2001)
    cl = 0.9 * np.sin(2 * np.pi * 0.5 * t)
    forces.plot_histories(fig, t, 3 + 0 * t, cl, 0.1 * cl, window=(10, 20))
    assert len(fig.axes) == 3 and _png(fig) > 1000
    forces.plot_histories(fig, t, 3 + 0 * t, cl)
    assert len(fig.axes) == 2
    f, amp, peak = forces.dominant_frequency(t, cl)
    assert peak == pytest.approx(0.5, abs=0.02)
    forces.plot_spectrum(fig, t, cl, st_scale=0.1 / 1.0)
    assert _png(fig) > 1000
    forces.plot_spectrum(fig, t[:4], cl[:4])  # too short: no crash
