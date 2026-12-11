"""Удары: быстрый кулак в голову находится, медленное касание плеча — нет."""
import numpy as np

import contacts
import hits
from test_contacts import person, reach


def punch(A, side, start, target, frames):
    w = contacts.WR[side]
    p0 = A[frames[0], w].copy()
    for k, f in enumerate(frames):
        t = (k + 1) / len(frames)
        reach(A, side, p0 + (np.asarray(target, float) - p0) * t, [f])


def test_fast_punch_found_slow_touch_not():
    A, B = person(0), person(0, facing=-1) + [0, 700, 0]          # стоят лицом друг к другу
    punch(A, "R", 0, (0, 700 - 140, 1650), range(20, 26))        # 6 кадров при 30 к/с ≈ 3.5 м/с в голову
    for f in range(26, 34):
        reach(A, "R", (0, 700 - 140, 1650), [f])
    punch(A, "L", 0, (-180, 700 - 100, 1450), range(40, 58))     # медленно к плечу
    out, _ = contacts.resolve([A, B], 30)
    ev = hits.detect(out, 30)
    assert len(ev) == 1, ev
    e = ev[0]
    assert e["attacker"] == 0 and e["victim"] == 1 and e["part_key"] == "head" and e["by_key"] == "fist_r"
    assert 22 <= e["frame"] <= 26 and e["speed"] > 2


def test_prop_hit_only_by_holder():
    A, B = person(0), person(0, facing=-1) + [0, 900, 0]
    F = len(A)
    pos = np.tile([0, 300.0, 1250], (F, 1))
    pos[30:36] = np.linspace([0, 300, 1250], [0, 900 - 140, 1250], 6)
    pos[36:] = pos[35]
    ev = hits.detect([A, B], 30, [("предмет 3", pos, np.zeros(F, int))])
    assert [(e["by"], e["victim"], e["part_key"]) for e in ev] == [("предмет 3", 1, "torso")]
    ev2 = hits.detect([A, B], 30, [("предмет 3", pos, np.ones(F, int))])   # держит сам B — себя не бьёт
    assert ev2 == []
