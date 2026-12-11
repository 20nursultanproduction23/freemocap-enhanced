"""Ручная перестановка актёров: edits.json + пересборка без поиска людей."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import mocap_multi

REC = os.path.join(os.environ.get("FREEMOCAP_TEST_DATA", ""), "two_actors_geometry_test")
MULTI = os.path.join(REC, "multi_actor")


def test_apply_swaps_order():
    sk = np.arange(3 * 10).reshape(3, 10, 1, 1).astype(float) * np.ones((1, 1, 2, 3))
    tr = {"skeleton": sk, "error": sk[..., 0], "ncams": sk[..., 0]}
    out = mocap_multi.apply_swaps(tr, [{"frame": 4, "a": 0, "b": 1}, {"frame": 6, "a": 1, "b": 2}])
    rows = out["skeleton"][:, :, 0, 0] // 10
    assert rows[:, 3].tolist() == [0, 1, 2]
    assert rows[:, 5].tolist() == [1, 0, 2]
    assert rows[:, 7].tolist() == [1, 2, 0]      # вторая правка — поверх первой
    same = mocap_multi.apply_swaps(tr, [{"frame": 4, "a": 0, "b": 1}, {"frame": 4, "a": 0, "b": 1}])
    assert np.array_equal(same["skeleton"], sk)


def _rebuild():
    r = subprocess.run([sys.executable, "-u", "mocap_multi.py", REC, "--rebuild"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


@pytest.mark.skipif(not os.path.isfile(os.path.join(MULTI, "tracks.npz")), reason="нет обработанной записи")
def test_rebuild_swaps_actors():
    ep = os.path.join(MULTI, "edits.json")
    raw = lambda i: np.load(os.path.join(MULTI, f"actor_{i}", "output_data", "raw_triangulated_133.npy"))
    try:
        if os.path.isfile(ep):
            os.remove(ep)
        _rebuild()
        a0, a1 = raw(0), raw(1)
        json.dump({"swaps": [{"frame": 100, "a": 0, "b": 1}]}, open(ep, "w"))
        _rebuild()
        b0, b1 = raw(0), raw(1)
        assert np.array_equal(b0[:100], a0[:100], equal_nan=True)
        assert np.array_equal(b0[100:], a1[100:], equal_nan=True)
        assert np.array_equal(b1[100:], a0[100:], equal_nan=True)
        rep = json.load(open(os.path.join(MULTI, "report.json"), encoding="utf-8"))
        assert rep["swaps"] == [{"frame": 100, "a": 0, "b": 1}]
    finally:
        if os.path.isfile(ep):
            os.remove(ep)
        _rebuild()
