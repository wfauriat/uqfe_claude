import json

import numpy as np
import pytest

from uqkit.hashing import config_hash, short_hash
from uqkit.space import (
    Beta,
    Dirac,
    Distribution,
    LogNormal,
    LogUniform,
    Normal,
    Parameter,
    ParameterSpace,
    TruncatedNormal,
    Uniform,
)

DISTS = [
    Uniform(-1, 3),
    Normal(1, 2),
    TruncatedNormal(0, 1, -1, 2),
    LogUniform(0.1, 10),
    LogNormal(0.2, 0.5),
    Beta(2, 3, 1, 4),
]


@pytest.mark.parametrize("d", DISTS, ids=lambda d: d.kind)
def test_roundtrip_and_moments(d):
    u = np.linspace(0.01, 0.99, 25)
    assert np.allclose(d.cdf(d.ppf(u)), u, atol=1e-10)
    x = d.sample(200_000, 1)
    assert abs(x.mean() - d.mean) < 0.02 * max(1, abs(d.mean)) + 4 * d.std / 450
    assert abs(x.std() - d.std) < 0.02 * d.std
    xs = d.ppf(np.array([0.3, 0.5, 0.7]))
    assert np.allclose(np.exp(d.logpdf(xs)), d.pdf(xs))
    assert Distribution.from_dict(json.loads(json.dumps(d.to_dict()))) == d
    lo, hi = d.support
    assert lo < hi


def test_pdf_integrates_to_one():
    for d in DISTS:
        lo, hi = d.ppf(1e-7), d.ppf(1 - 1e-7)
        x = np.linspace(lo, hi, 200001)
        assert abs(np.trapezoid(d.pdf(x), x) - 1) < 1e-3


def test_germ():
    assert Uniform(2, 6).germ == ("legendre", (4.0, 2.0))
    assert Normal(1, 2).germ == ("hermite", (1.0, 2.0))
    assert LogNormal(0, 1).germ is None


def test_dirac():
    d = Dirac(2.5)
    assert d.mean == 2.5 and d.std == 0 and np.all(d.sample(3, 0) == 2.5)


def make_space():
    return ParameterSpace(
        [
            Parameter("a", Uniform(0, 2)),
            Parameter("b", Normal(1, 0.5), role="calibrated", unit="m"),
            Parameter("c", LogUniform(1, 100), role="design"),
            Parameter("f", Dirac(7.0), role="fixed"),
        ]
    )


def test_space_unit_maps_and_json():
    sp = make_space()
    assert sp.names == ["a", "b", "c", "f"] and sp.dim == 4
    X = sp.sample(50, 3)
    assert np.allclose(sp.from_unit(sp.to_unit(X)), X)
    U = sp.to_unit(X)
    assert U.min() >= 0 and U.max() <= 1
    sp2 = ParameterSpace.from_dict(json.loads(json.dumps(sp.to_dict())))
    assert sp2.names == sp.names and sp2["b"].dist == sp["b"].dist and sp2["b"].unit == "m"
    assert sp.subset(roles=("uncertain", "calibrated")).names == ["a", "b"]
    assert sp.subset("fixed").names == ["f"]
    nom = sp.nominal()
    assert nom["a"] == 1.0 and nom["f"] == 7.0
    dicts = sp.as_dicts(np.array([[0.5, 1, 2, -99.0]]))
    assert dicts == [{"a": 0.5, "b": 1.0, "c": 2.0, "f": 7.0}]
    b = sp.bounds()
    assert b[0].tolist() == [0, 2] and np.all(np.isfinite(b))


def test_logpdf_matches_sum():
    sp = ParameterSpace([Parameter("a", Uniform(0, 2)), Parameter("b", Normal(0, 1))])
    X = np.array([[0.5, 0.3]])
    expect = np.log(0.5) + (-0.5 * 0.09 - 0.5 * np.log(2 * np.pi))
    assert np.allclose(sp.logpdf(X), expect)


def test_hash_stability():
    a = {"x": 1.0, "y": np.float64(0.1), "z": np.array([1, 2])}
    b = {"z": [1, 2], "y": 0.1, "x": np.float32(1.0)}
    assert config_hash(a) == config_hash(b)
    assert config_hash({"x": 1.0}) != config_hash({"x": 1.0000000001})
    assert len(config_hash(a)) == 64 and short_hash(a, 8) == config_hash(a)[:8]
    assert config_hash({"p": {"a": 1, "b": 2}}) == config_hash({"p": {"b": 2, "a": 1}})
