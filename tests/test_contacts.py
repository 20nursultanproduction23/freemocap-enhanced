"""Касания: рука внутри чужого тела выталкивается, почти-касание прижимается, рукопожатие сводится."""
import numpy as np
import contacts


def person(x0, F=60, facing=1):
    sk = np.full((F, 553, 3), np.nan)
    b = {11: (-180, 0, 1450), 12: (180, 0, 1450), 23: (-100, 0, 950), 24: (100, 0, 950),
         25: (-100, 0, 500), 26: (100, 0, 500), 27: (-100, 0, 80), 28: (100, 0, 80), 7: (-70, 0, 1650), 8: (70, 0, 1650),
         13: (-200, 0, 1150), 14: (200, 0, 1150), 15: (-200, 0, 900), 16: (200, 0, 900)}
    for k, v in b.items():
        sk[:, k] = np.array(v, float) * [1, facing, 1] + [x0, 0, 0]
    for s, w in (("L", 15), ("R", 16)):
        h0 = contacts.HAND0[s]
        sk[:, h0:h0 + 21] = sk[:, [w]] + np.linspace(0, 80, 21)[:, None] * [0, 0, -1]
        sk[:, contacts.HAND_BODY[s]] = sk[:, [w]] + [0, 0, -70]
    return sk


def reach(sk, side, target, frames):
    """кисть стороны side в точку target (запястье), локоть посередине"""
    w, e, sh = contacts.WR[side], contacts.EL[side], contacts.SH[side]
    for f in frames:
        d = np.asarray(target, float) - sk[f, w]
        idx = [w] + list(range(contacts.HAND0[side], contacts.HAND0[side] + 21)) + contacts.HAND_BODY[side]
        sk[f, idx] += d
        sk[f, e] = (sk[f, sh] + sk[f, w]) / 2 + [0, 0, -60]


def min_gap(A, B, f, side="R"):
    """наименьший зазор кисти A до любой капсулы B (мм, < 0 — внутри)"""
    hp = contacts._hand_pts(A, side)[f]
    g = []
    for a_k, b_k, r in contacts.CAPS:
        q = contacts._seg_closest(hp[None], contacts._pt(B, a_k)[f:f + 1], contacts._pt(B, b_k)[f:f + 1])[0]
        g.append(np.linalg.norm(hp - q, axis=-1).min() - r)
    return min(g)


def test_hand_pushed_out_of_body():
    a, b = person(0), person(600)
    reach(a, "R", (600 - 60, 0, 1200), range(20, 40))     # правая кисть A в груди B
    out, ev = contacts.resolve([a, b], 30)
    assert min_gap(a, b, 30) < -50        # до правки кисть глубоко внутри
    assert min_gap(out[0], out[1], 30) > -1.5
    assert any(e["type"] == "hand_body" and e["actor"] == 0 for e in ev)
    # длины плеча и предплечья сохранены
    l1 = np.linalg.norm(out[0][30, 14] - out[0][30, 12]); l2 = np.linalg.norm(out[0][30, 16] - out[0][30, 14])
    L1 = np.linalg.norm(a[0, 14] - a[0, 12]); L2 = np.linalg.norm(a[0, 16] - a[0, 14])
    assert abs(l1 - L1) < 2 and abs(l2 - L2) < 2


def test_near_touch_snapped():
    a, b = person(0), person(800)
    reach(a, "R", (800, -150, 1250), range(10, 50))   # спереди, зазор ~15 мм до груди
    out, ev = contacts.resolve([a, b], 30)
    assert min_gap(a, b, 30) > 5          # до правки был зазор
    gap = min_gap(out[0], out[1], 30)
    assert abs(gap) < 3, gap


def test_far_hand_untouched():
    a, b = person(0), person(2000)
    out, ev = contacts.resolve([a, b], 30)
    assert np.allclose(np.nan_to_num(out[0]), np.nan_to_num(a)) and not ev


def test_handshake_palms_meet():
    a, b = person(0), person(1000, facing=-1)
    reach(a, "R", (470, 0, 1100), range(15, 45))
    reach(b, "L", (530, 0, 1100), range(15, 45))
    out, ev = contacts.resolve([a, b], 30)
    d = np.linalg.norm(contacts._palm(out[0], "R")[30] - contacts._palm(out[1], "L")[30])
    assert abs(d - 2 * contacts.PALM_HALF) < 4, d
    assert any(e["type"] == "hand_hand" for e in ev)


def test_hand_out_of_own_chest():
    a = person(0)
    reach(a, "R", (0, 0, 1200), range(20, 40))          # своя правая кисть в своей груди
    out, ev = contacts.resolve([a], 30)
    hp = contacts._hand_pts(out[0], "R")[30]
    q = contacts._seg_closest(hp[None], contacts._pt(out[0], "shc")[30:31], contacts._pt(out[0], "hipc")[30:31])[0]
    assert np.linalg.norm(hp - q, axis=-1).min() >= 110 - 1.5
    assert any(e["type"] == "self" for e in ev)


def test_hand_at_side_untouched():
    a = person(0)
    out, ev = contacts.resolve([a], 30)                 # руки опущены вдоль тела — ничего не трогаем
    assert not ev and np.allclose(np.nan_to_num(out[0]), np.nan_to_num(a))
