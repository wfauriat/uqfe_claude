"""Snapshot frames (services, no Qt): record plumbing, vectorised frames, update latency."""

from __future__ import annotations

import time

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from uqfe_workbench.services import case, results  # noqa: E402
from uqfe_workbench.services.plotting import fields  # noqa: E402


def test_record_carries_snapshots_and_round_trips(snap_record, tmp_path):
    sn = snap_record.snapshots
    assert sn["mode"] == "uniform" and 2 <= len(sn["t"]) <= 6
    assert sn["u"].dtype == np.float32 and "snapshots" not in snap_record.info
    assert results.has_snapshots(snap_record)
    snap_record.save(tmp_path, "r")
    back = case.RunRecord.load(tmp_path, "r")
    assert back.snapshots["mode"] == "uniform"
    assert np.array_equal(back.snapshots["u"], sn["u"]) and np.array_equal(
        back.snapshots["t"], sn["t"]
    )


def test_frames_all_fields_and_vorticity_matches_reference(snap_record):
    sn = snap_record.snapshots
    n = len(sn["t"])
    rt = results.refined_triangulation(0, snap_record.geometry_params())
    for name in results.SNAPSHOT_FIELDS:
        fr = results.snapshot_frames(snap_record, name)
        assert fr.frames.shape == (n, rt.x.shape[0]) and fr.frames.dtype == np.float32
        assert np.all(np.isfinite(fr.frames)) and fr.vmax > fr.vmin
        if name in ("u_y", "vorticity"):
            assert fr.vmin == -fr.vmax
    N = rt.x.shape[0]
    u = sn["u"][-1].astype(float)
    ref = results.compute_vorticity(0, snap_record.geometry_params(), u[:N], u[N:])
    fr = results.snapshot_frames(snap_record, "vorticity")
    nodes = rt.to_nodes(ref, "P1")
    assert np.allclose(fr.frames[-1], nodes, rtol=1e-4, atol=1e-4 * np.abs(nodes).max())


def test_no_snapshots_is_an_error(steady_record):
    assert not results.has_snapshots(steady_record)
    with pytest.raises(ValueError):
        results.snapshot_frames(steady_record, "speed")


def test_frame_update_latency_level0(snap_record):
    fr = results.snapshot_frames(snap_record, "speed")
    rt = results.refined_triangulation(0, snap_record.geometry_params())
    art = fields.FrameArtist(rt, fr.frames, fr.t, (fr.vmin, fr.vmax), "viridis",
                             results.obstacle_outline(snap_record), "speed")  # fmt: skip
    fig = Figure(figsize=(7, 3.2), layout="constrained")
    canvas = FigureCanvasAgg(fig)
    art.draw(fig)
    art.freeze_layout(fig)
    coll = art.coll
    upd, full = [], []
    for k in range(20):
        t0 = time.perf_counter()
        art.update(k % len(fr.t))
        t1 = time.perf_counter()
        canvas.draw()
        upd.append(t1 - t0)
        full.append(time.perf_counter() - t0)
    assert art.coll is coll  # the same single artist is reused
    assert np.median(upd) < 0.005  # set_array only
    assert np.median(full) < 0.05, f"update+draw {1e3 * np.median(full):.1f} ms"
    assert len([c for c in fig.axes[0].collections]) == 1  # no per-frame contours


def test_export_gif(snap_record, tmp_path):
    fr = results.snapshot_frames(snap_record, "u_x")
    rt = results.refined_triangulation(0, snap_record.geometry_params())
    art = fields.FrameArtist(rt, fr.frames, fr.t, (fr.vmin, fr.vmax), "viridis", None, "u_x")
    p = fields.export_animation(str(tmp_path / "a.gif"), art, fps=10, dpi=40)
    assert (tmp_path / "a.gif").read_bytes()[:3] == b"GIF" and p.endswith("a.gif")
