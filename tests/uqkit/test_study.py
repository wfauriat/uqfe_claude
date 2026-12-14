import os
import time
import uuid

import numpy as np

from uqkit.model import ModelResult, Status
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.study import Study, throughput_benchmark


class ToyModel:
    """Picklable toy: scalar s = x + 2y, field = [x, y]; fails for x < 0; logs calls to files."""

    def __init__(self, logdir=None, sleep=0.0):
        self.logdir, self.sleep = logdir, sleep

    def __call__(self, params):
        if self.logdir:
            open(os.path.join(self.logdir, uuid.uuid4().hex), "w").close()
        if self.sleep:
            time.sleep(self.sleep)
        x, y = params["x"], params["y"]
        if x < 0:
            raise ValueError("negative x")
        return ModelResult(Status.OK, {"s": x + 2 * y}, {"f": np.array([x, y])})


def space():
    return ParameterSpace([Parameter("x", Uniform(-1, 1)), Parameter("y", Uniform(0, 1))])


def ncalls(d):
    return len(os.listdir(d))


def test_resumability(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    st = Study(ToyModel(str(logs)), space(), tmp_path / "st", "toy-v1")
    X = np.column_stack([np.linspace(0.1, 1, 10), np.linspace(0, 1, 10)])
    ds1 = st.run(X[:4], progress=False)
    assert ncalls(logs) == 4 and len(ds1) == 4
    ds = st.run(X, progress=False)
    assert ncalls(logs) == 10  # only 6 new
    assert np.allclose(ds.scalars["s"], X[:, 0] + 2 * X[:, 1])
    assert np.allclose(ds.fields["f"], X)
    assert all("wall_time" in i for i in ds.info)
    st.run(X, progress=False)
    assert ncalls(logs) == 10
    assert len(list((tmp_path / "st" / "runs").glob("*.npz"))) == 10
    # a different model_id does not reuse
    Study(ToyModel(str(logs)), space(), tmp_path / "st", "toy-v2").run(X[:2], progress=False)
    assert ncalls(logs) == 12


def test_failures_recorded(tmp_path):
    st = Study(ToyModel(), space(), tmp_path, "toy")
    X = np.array([[0.5, 0.5], [-0.5, 0.2], [0.2, 0.1]])
    ds = st.run(X, progress=False)
    assert ds.status.tolist() == [0, int(Status.ERROR), 0]
    assert np.isnan(ds.scalars["s"][1])
    assert "ValueError" in ds.info[1]["traceback"]
    assert ds.summary()["ERROR"] == 1
    # list of dicts input
    ds2 = st.run([{"x": 0.5, "y": 0.5}], progress=False)
    assert ds2.status.tolist() == [0]


def test_parallel(tmp_path):
    st = Study(ToyModel(sleep=0.01), space(), tmp_path, "par")
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.random(12), rng.random(12)])
    ds = st.run(X, n_workers=2, progress=False)
    assert ds.ok_mask.all()
    assert np.allclose(ds.scalars["s"], X[:, 0] + 2 * X[:, 1])


def test_timeout(tmp_path):
    st = Study(ToyModel(sleep=2.0), space(), tmp_path, "to")
    t0 = time.time()
    ds = st.run(np.array([[0.5, 0.5]]), timeout=0.2, progress=False)
    assert ds.status[0] == int(Status.TIMEOUT) and time.time() - t0 < 1.5


def test_throughput_benchmark():
    X = np.random.default_rng(0).random((6, 2))
    out = throughput_benchmark(ToyModel(), X, (1, 2), space=space())
    assert set(out) == {1, 2} and all(v > 0 for v in out.values())


def test_should_stop_keeps_completed_and_resumes(tmp_path):
    X = np.column_stack([np.linspace(0.1, 0.9, 6), np.full(6, 0.5)])
    for n_workers in (1, 2):
        d = tmp_path / f"w{n_workers}"
        st = Study(ToyModel(sleep=0.05), space(), d, "stop")
        ds = st.run(X, n_workers=n_workers, progress=False, should_stop=lambda: True)
        assert len(ds.X) == 0  # stopped before anything started
        n_calls = []

        def stop_after_two(n_calls=n_calls, st=st):
            n_calls.append(1)
            return len(list(st.runs_dir.glob("*.npz"))) >= 2

        ds = st.run(X, n_workers=n_workers, progress=False, should_stop=stop_after_two)
        assert 2 <= len(ds.X) < 6 and ds.ok_mask.all()
        n_done = len(ds.X)
        ds2 = st.run(X, n_workers=n_workers, progress=False)  # resume, completed runs kept
        assert len(ds2.X) == 6 and ds2.ok_mask.all()
        assert len(list(st.runs_dir.glob("*.npz"))) == 6 and n_done <= 6
