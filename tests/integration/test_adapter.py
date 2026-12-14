"""Adapter tests: parameter mapping, status mapping, weights, vorticity, pool study."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from ufe.dfg.case import DFGConfig
from ufe_uq import CylinderModel, params_to_config
from uqkit.model import Status
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.study import Study


def test_param_mapping():
    base = DFGConfig()
    c = params_to_config({"Re": 100.0, "nu": 1e-3, "radius": 0.04, "aspect": 4.0}, base)
    assert c.U_max == pytest.approx(1.5 * 100 * 1e-3 / 0.1)
    assert c.Re == pytest.approx(100.0)
    assert c.a * c.b == pytest.approx(0.04**2) and c.b / c.a == pytest.approx(4.0)
    with pytest.raises(ValueError):
        params_to_config({"foo": 1.0}, base)
    with pytest.raises(ValueError):
        params_to_config({"Re": 10.0, "U_max": 0.3}, base)


def test_picklable_and_unknown_param():
    m = CylinderModel(level=0)
    assert pickle.loads(pickle.dumps(m)).level == 0
    assert m({"bogus": 1.0}).status == Status.INVALID_INPUT


def test_steady_run_fields_and_weights():
    m = CylinderModel(level=0)
    r = m({})
    assert r.ok and r.scalars["C_D"] == pytest.approx(5.58, rel=0.02)
    assert r.scalars["Re"] == pytest.approx(20.0)
    for name, v in r.fields.items():
        W = m.field_weights(name)
        assert W.shape == (v.size, v.size) and m.node_coordinates(name).shape[0] == v.size
        assert v @ (W @ v) > 0
    # vorticity of the reference run: antisymmetric structure, finite, nonzero
    assert np.abs(r.fields["vorticity"]).max() > 1.0
    assert r.info["config_hash"] and r.info["n_dofs"] > 0
    # L2 norm of speed is roughly the mean-speed scale
    sp_ = r.fields["speed"]
    area = m.field_weights("speed").sum()
    assert area == pytest.approx(2.2 * 0.41 - np.pi * 0.05**2, rel=1e-3)
    assert 0 < np.sqrt(sp_ @ m.field_weights("speed") @ sp_ / area) < 0.3


def test_invalid_and_error():
    m = CylinderModel(level=0)
    assert m({"yc": 0.05}).status == Status.INVALID_INPUT  # touches the walls
    assert m({"radius": -1.0}).status == Status.INVALID_INPUT
    bad = CylinderModel(level=0, base=DFGConfig(extra={"max_picard": 1, "max_newton": 0}))
    r = bad({})
    assert r.status != Status.OK and r.scalars == {} and r.fields == {}
    assert r.status in (Status.NOT_CONVERGED, Status.DIVERGED, Status.ERROR)


def test_pool_study(tmp_path):
    space = ParameterSpace(
        [
            Parameter("Re", Uniform(5.0, 30.0)),
            Parameter("yc", Uniform(0.03, 0.25)),  # low end touches the wall
        ]
    )
    X = np.column_stack([np.linspace(5, 30, 8), np.array([0.15, 0.18, 0.2, 0.04] * 2)])
    st = Study(CylinderModel(level=0), space, tmp_path, model_id="t-adapter")
    ds = st.run(X, n_workers=4, progress=False)
    status = np.asarray(ds.status)
    assert status.shape == (8,)
    assert (status == int(Status.OK)).sum() >= 6
    assert (status == int(Status.INVALID_INPUT)).sum() == 2
