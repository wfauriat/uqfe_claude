import numpy as np

from uqkit.data import Dataset
from uqkit.model import ModelResult, Status


def results():
    return [
        ModelResult(Status.OK, {"a": 1.0}, {"u": np.array([1.0, 2.0])}, {"k": 1}),
        ModelResult(Status.DIVERGED, info={"msg": "boom"}),
        ModelResult(Status.OK, {"a": 3.0, "b": 5.0}, {"u": np.array([3.0, 4.0])}),
    ]


def test_from_results_and_masks(tmp_path):
    X = np.arange(6.0).reshape(3, 2)
    ds = Dataset.from_results(["p", "q"], X, results())
    assert ds.ok_mask.tolist() == [True, False, True]
    assert np.isnan(ds.scalars["a"][1]) and np.isnan(ds.scalars["b"][0])
    assert np.isnan(ds.fields["u"][1]).all() and ds.fields["u"].shape == (3, 2)
    assert ds.summary() == {"total": 3, "OK": 2, "DIVERGED": 1}
    sub = ds.subset(ds.ok_mask)
    assert len(sub) == 2 and sub.fields["u"][1].tolist() == [3.0, 4.0]
    assert sub.info[0] == {"k": 1}

    ds.save(tmp_path / "d")
    back = Dataset.load(tmp_path / "d")
    assert back.param_names == ["p", "q"] and np.array_equal(back.X, X)
    assert np.array_equal(back.status, ds.status)
    assert np.array_equal(back.scalars["a"], ds.scalars["a"], equal_nan=True)
    assert np.array_equal(back.fields["u"], ds.fields["u"], equal_nan=True)
    assert back.info[1] == {"msg": "boom"}


def test_concat():
    r = results()
    d1 = Dataset.from_results(["p"], np.array([[0.0], [1.0]]), r[:2])
    d2 = Dataset.from_results(["p"], np.array([[2.0]]), r[2:])
    c = Dataset.concat([d1, d2])
    assert len(c) == 3 and c.scalars["a"][2] == 3.0 and np.isnan(c.scalars["b"][0])
    assert c.fields["u"].shape == (3, 2)
