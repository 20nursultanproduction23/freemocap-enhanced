"""
Касания между актёрами: рукопожатие, удар, захват. Руки не проходят сквозь чужое тело и ровно касаются.

Тело каждого актёра — набор «капсул» (палка с толщиной): туловище, голова, плечо, предплечье, бедро, голень.
Для каждой кисти актёра A (запястье + 21 точка пальцев) по каждому кадру:
  * кисть внутри капсулы актёра B  -> выталкиваем кисть на поверхность (по нормали);
  * кисть почти касается (зазор до 2.5 см) не меньше 0.2 с -> прижимаем к поверхности: это касание/захват,
    трекер просто чуть промахнулся;
  * ладони двоих ближе 8 см -> рукопожатие/хлопок: сводим ладони ровно навстречу, каждую на половину.
Сдвиг кисти сглаживается по времени (без рывков), а локоть пересчитывается так, чтобы длины плеча и предплечья
не поменялись (простая двухкостная обратная кинематика: плечо на месте, запястье в новой точке).

Вход и выход — список (F,553,3) в мм, раскладка MediaPipe (тело 33, правая рука 21, левая 21, лицо 478).
"""
import numpy as np

# MediaPipe 33
SH = {"L": 11, "R": 12}
EL = {"L": 13, "R": 14}
WR = {"L": 15, "R": 16}
HAND_BODY = {"L": [17, 19, 21], "R": [18, 20, 22]}       # мизинец, указательный, большой в теле
HAND0 = {"R": 33, "L": 54}                                # 21 точка кисти
# капсулы: (точка a, точка b, радиус мм); точки — индексы тела или особые 'shc','hipc','head'
CAPS = [("shc", "hipc", 135), ("head", "head", 95),
        (11, 13, 50), (13, 15, 40), (12, 14, 50), (14, 16, 40),
        (23, 25, 75), (25, 27, 55), (24, 26, 75), (26, 28, 55)]
# своё тело для своей кисти: без своей же руки, капсулы чуть тоньше (кисть лежит на животе/бедре — это не прошивка)
SELF_CAPS = {"L": [("shc", "hipc", 110), ("head", "head", 90), (12, 14, 45), (14, 16, 35),
                   (23, 25, 62), (24, 26, 62)],
             "R": [("shc", "hipc", 110), ("head", "head", 90), (11, 13, 45), (13, 15, 35),
                   (23, 25, 62), (24, 26, 62)]}
TOUCH_GAP = 25.0       # мм: ближе — считаем касанием и прижимаем
PALM_HALF = 15.0       # полтолщины ладони, мм
SHAKE_DIST = 80.0      # ладони ближе — рукопожатие


def _pt(sk, k):
    if k == "shc":
        return (sk[:, 11] + sk[:, 12]) / 2
    if k == "hipc":
        return (sk[:, 23] + sk[:, 24]) / 2
    if k == "head":
        return (sk[:, 7] + sk[:, 8]) / 2
    return sk[:, k]


def _seg_closest(p, a, b):
    """p (F,n,3), a/b (F,3) -> ближайшая точка на отрезке (F,n,3)"""
    ab = (b - a)[:, None]
    L2 = np.maximum((ab ** 2).sum(-1), 1e-9)
    t = np.clip(((p - a[:, None]) * ab).sum(-1) / L2, 0, 1)
    return a[:, None] + t[..., None] * ab


def _hand_pts(sk, side):
    return np.concatenate([sk[:, [WR[side]]], sk[:, HAND0[side]:HAND0[side] + 21], sk[:, HAND_BODY[side]]], 1)


def _palm(sk, side):
    h = sk[:, HAND0[side]:HAND0[side] + 21]
    c = np.nanmean(h[:, [0, 5, 9, 13, 17]], 1)
    return np.where(np.isfinite(c), c, sk[:, WR[side]])


def _smooth(off, k):
    if k < 1:
        return off
    w = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    w /= w.sum()
    pad = np.pad(off, ((3 * k, 3 * k), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], w, mode="valid") for i in range(3)], 1)


def _runs(mask, min_len):
    out, f0 = [], None
    for f, m in enumerate(np.append(mask, False)):
        if m and f0 is None:
            f0 = f
        elif not m and f0 is not None:
            if f - f0 >= min_len:
                out.append((f0, f - 1))
            f0 = None
    return out


def _two_bone(sh, el, wr_new, l1, l2):
    """Локоть так, чтобы |sh-el|=l1, |el-wr|=l2, в плоскости старого локтя."""
    d = wr_new - sh
    D = np.linalg.norm(d, axis=-1, keepdims=True)
    D = np.clip(D, 1e-6, l1 + l2 - 1e-3)
    u = d / D
    pole = el - sh
    pole = pole - (pole * u).sum(-1, keepdims=True) * u
    pn = np.linalg.norm(pole, axis=-1, keepdims=True)
    pole = np.where(pn > 1e-6, pole / np.maximum(pn, 1e-9), 0)
    a = (l1 ** 2 - l2 ** 2 + D ** 2) / (2 * D)
    h = np.sqrt(np.maximum(l1 ** 2 - a ** 2, 0))
    return sh + u * a + pole * h


def resolve(fulls, fps):
    fulls = [np.array(x, dtype=np.float64, copy=True) for x in fulls]
    F = min(len(x) for x in fulls)
    events = []
    k_s = max(1, int(round(fps / 15)))
    min_touch = max(2, int(round(0.2 * fps)))
    offsets = {(i, s): np.zeros((F, 3)) for i in range(len(fulls)) for s in "LR"}
    need = {(i, s): np.zeros(F) for i in range(len(fulls)) for s in "LR"}   # обязательный сдвиг по нормали
    normals = {(i, s): np.zeros((F, 3)) for i in range(len(fulls)) for s in "LR"}
    with np.errstate(all="ignore"):
        # 1) кисть против чужого тела
        for i, A in enumerate(fulls):
            for j, B in enumerate(fulls):
                for s in "LR":
                    me = i == j
                    hp = _hand_pts(A[:F], s)                       # (F,n,3)
                    best_pen = np.full(F, -np.inf)                  # глубина (+ внутри, - зазор)
                    best_n = np.zeros((F, 3))
                    for a_k, b_k, r in (SELF_CAPS[s] if me else CAPS):
                        a, b = _pt(B[:F], a_k), _pt(B[:F], b_k)
                        q = _seg_closest(hp, a, b)
                        v = hp - q
                        d = np.linalg.norm(v, axis=-1)
                        pen = r - d                                  # (F,n)
                        pen = np.where(np.isfinite(pen), pen, -np.inf)
                        k = np.argmax(pen, 1)
                        pk = pen[np.arange(F), k]
                        upd = pk > best_pen
                        dk = d[np.arange(F), k]
                        nv = v[np.arange(F), k] / np.maximum(dk, 1e-6)[:, None]
                        # кисть ровно на оси капсулы — направление не определено: выталкиваем к своему локтю
                        flat = np.nan_to_num(dk, nan=1.0) < 1.0
                        if flat.any():
                            qk = q[np.arange(F), k]
                            ab = b - a
                            u = ab / np.maximum(np.linalg.norm(ab, axis=-1, keepdims=True), 1e-9)
                            w = A[:F, EL[s]] - qk
                            w = w - (w * u).sum(-1, keepdims=True) * u
                            w /= np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-9)
                            nv = np.where(flat[:, None], w, nv)
                        best_pen = np.where(upd, pk, best_pen)
                        best_n = np.where(upd[:, None], nv, best_n)
                    inside = best_pen > 0
                    near = (best_pen > -TOUCH_GAP) & ~inside
                    touch = np.zeros(F, bool)
                    if not me:                                   # к своему телу не прижимаем — только не даём пройти
                        for f0, f1 in _runs(inside | near, min_touch):
                            touch[f0:f1 + 1] = True
                    fix = np.where(inside | touch, best_pen, 0.0)        # сколько сдвинуть по нормали (может быть <0 — прижать)
                    fix = np.where(np.isfinite(fix), fix, 0.0)
                    key = (i, s)
                    m = np.abs(fix) > np.abs(need[key])
                    need[key] = np.where(m, fix, need[key])
                    normals[key] = np.where(m[:, None], best_n, normals[key])
                    for f0, f1 in _runs(inside | touch, 1):
                        events.append({"type": "self" if me else "hand_body", "actor": i, "hand": s, "other": j,
                                       "from": int(f0), "to": int(f1),
                                       "fix_mm": round(float(np.nanmax(np.abs(fix[f0:f1 + 1]))), 1)})
        for key in offsets:
            offsets[key] = normals[key] * need[key][:, None]
        # 2) ладонь к ладони
        n = len(fulls)
        for i in range(n):
            for j in range(i + 1, n):
                for si in "LR":
                    for sj in "LR":
                        pa, pb = _palm(fulls[i][:F], si), _palm(fulls[j][:F], sj)
                        pa2, pb2 = pa + offsets[(i, si)], pb + offsets[(j, sj)]
                        v = pb2 - pa2
                        d = np.linalg.norm(v, axis=-1)
                        close = np.isfinite(d) & (d < SHAKE_DIST)
                        runs = _runs(close, min_touch)
                        for f0, f1 in runs:
                            sl = slice(f0, f1 + 1)
                            u = v[sl] / np.maximum(d[sl], 1e-6)[:, None]
                            corr = (d[sl] - 2 * PALM_HALF)[:, None] * u / 2
                            offsets[(i, si)][sl] += corr
                            offsets[(j, sj)][sl] -= corr
                            events.append({"type": "hand_hand", "actor": i, "hand": si, "other": j, "other_hand": sj,
                                           "from": int(f0), "to": int(f1),
                                           "fix_mm": round(float(np.nanmax(np.abs(d[sl] - 2 * PALM_HALF)) / 2), 1)})
        # 3) сгладить и применить
        for (i, s), off in offsets.items():
            if not np.any(off):
                continue
            sm = _smooth(off, k_s)
            nn = normals[(i, s)]
            req = need[(i, s)]
            along = (sm * nn).sum(-1)
            short = np.where(req > 0, np.maximum(req - along, 0), 0)    # не дать сглаживанию вернуть руку внутрь
            sm = sm + nn * short[:, None]
            A = fulls[i]
            idx = [WR[s]] + list(range(HAND0[s], HAND0[s] + 21)) + HAND_BODY[s]
            sh, el, wr = A[:F, SH[s]], A[:F, EL[s]], A[:F, WR[s]]
            l1 = np.nanmedian(np.linalg.norm(el - sh, axis=-1))
            l2 = np.nanmedian(np.linalg.norm(wr - el, axis=-1))
            A[:F, idx] += sm[:, None]
            moved = np.linalg.norm(sm, axis=-1) > 0.5
            el_new = _two_bone(sh, el, A[:F, WR[s]], l1, l2)
            ok = moved & np.isfinite(el_new).all(-1)
            A[:F, EL[s]] = np.where(ok[:, None], el_new, el)
    events.sort(key=lambda e: e["from"])
    return fulls, events
