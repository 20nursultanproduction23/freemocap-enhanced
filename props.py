"""
Оружие и предметы по бумажной метке (ArUco).

На меч, щит, кружку клеится напечатанная метка (словарь 5x5, номера 0–99; печать: python props.py --print 0 3).
Метки 5x5 нарочно другие, чем на доске калибровки FreeMoCap (4x4): доска в кадре за предмет не считается.
Программа:
  1. находит метку на каждом кадре каждой камеры (кэш props_2d.npz), с тем же выравниванием камер по времени,
     что и люди;
  2. сводит 4 угла метки в 3D по калибровке -> положение и поворот предмета на каждом кадре;
  3. определяет, в чьей руке предмет (ближайшая кисть любого актёра);
  4. когда метку не видно (повернули ребром, закрыли рукой) — ведёт предмет вместе с этой кистью,
     сохраняя хват, плавно переходя к новому хвату после пропуска; разовые выбросы отбрасываются.
Результат: multi_actor/props/prop_<номер>.npz — pos (F,3) мм, rot (F,3,3) в осях калибровки,
holder (F,2) [актёр, 0 левая/1 правая/-1 нет], seen (F,) метка видна.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DICT = cv2.aruco.DICT_5X5_100
MAX_AT_ONCE = 6           # больше меток разом на одной камере — это лист с метками/доска, не предметы
BADGES = (40, 41, 42, 43)  # метки на груди: 40 — всегда «Актёр 1», 41 — «Актёр 2»…
BADGE_DIST = 300.0        # мм от середины груди
MAX_FILL_S = 3.0          # дольше — предмет считается выпущенным (держим на последнем месте)
HOLD_DIST = 350.0         # мм: дальше от кисти — предмет не в руке


def _detector():
    d = cv2.aruco.getPredefinedDictionary(DICT)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def detect_2d(videos, cache, n_frames):
    """-> {id: (C,F,4,2) пиксели, NaN где не видно}"""
    if os.path.isfile(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["videos"]) == [os.path.basename(v) for v in videos]:
            return z["marks"].item()
    det = _detector()
    marks = {}
    C = len(videos)
    for c, v in enumerate(videos):
        cap = cv2.VideoCapture(v)
        for f in range(n_frames):
            ok, img = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = det.detectMarkers(g)
            if ids is None or len(ids) > MAX_AT_ONCE:
                continue
            for k, mid in enumerate(ids.ravel()):
                m = marks.setdefault(int(mid), np.full((C, n_frames, 4, 2), np.nan))
                m[c, f] = corners[k].reshape(4, 2)
        cap.release()
    np.savez(cache, marks=np.array(marks, dtype=object), videos=np.array([os.path.basename(v) for v in videos]))
    return marks


def _resample(m, sample):
    """m (C,F,4,2) в целых кадрах -> в дробных sample[c,f]"""
    if sample is None:
        return m
    C, F = m.shape[:2]
    out = np.full_like(m, np.nan)
    for c in range(C):
        s = np.clip(sample[c, :F], 0, F - 1)
        i0 = np.floor(s).astype(int)
        i1 = np.minimum(i0 + 1, F - 1)
        w = (s - i0)[:, None, None]
        a, b = m[c, i0], m[c, i1]
        out[c] = np.where(np.isfinite(b), a * (1 - w) + b * w, a)
    return out


def triangulate(m, calib, max_err=6.0):
    """m (C,F,4,2) -> углы (F,4,3) мм, ошибка (F,)"""
    from mocap_multi import robust_point
    K, D = calib["camera_matrices"], calib["distortions"]
    P = np.stack([k @ e for k, e in zip(K, calib["extrinsic_matrices"])])
    C, F = m.shape[:2]
    und = m.copy()
    for c in range(C):
        ok = np.isfinite(m[c, :, 0, 0])
        if ok.any() and np.any(D[c]):
            pts = m[c, ok].reshape(-1, 1, 2)
            und[c, ok] = cv2.undistortPoints(pts, K[c], D[c], P=K[c]).reshape(-1, 4, 2)
    X = np.full((F, 4, 3), np.nan)
    err = np.full(F, np.nan)
    for f in range(F):
        cams = np.where(np.isfinite(und[:, f, 0, 0]))[0]
        if len(cams) < 2:
            continue
        es = []
        for k in range(4):
            sc = np.zeros(C)
            sc[cams] = 1.0
            x, e, _ = robust_point(P, np.nan_to_num(und[:, f, k]), sc, 0.5, max_err)
            if x is None:
                break
            X[f, k] = x
            es.append(e)
        if len(es) == 4:
            err[f] = np.mean(es)
        else:
            X[f] = np.nan
    return X, err


def corners_to_pose(X):
    """углы (F,4,3) -> центр (F,3), поворот (F,3,3) столбцы = оси метки (x вправо, y вверх по метке, z из метки)"""
    c = X.mean(1)
    x = (X[:, 1] - X[:, 0]) + (X[:, 2] - X[:, 3])
    y = (X[:, 0] - X[:, 3]) + (X[:, 1] - X[:, 2])
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    z = np.cross(x, y)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return c, np.stack([x, y, z], -1)


def hand_frames(multi):
    """{(actor, side): (pos (F,3), rot (F,3,3))} — опорная система кисти: запястье, к среднему пальцу, к мизинцу"""
    out = {}
    for d in sorted(glob.glob(os.path.join(multi, "actor_*"))):
        try:
            a = int(os.path.basename(d).split("_")[1])
        except ValueError:
            continue
        od = os.path.join(d, "output_data")
        for side, fn in ((0, "mediapipe_left_hand_3d_xyz.npy"), (1, "mediapipe_right_hand_3d_xyz.npy")):
            p = os.path.join(od, fn)
            if not os.path.isfile(p):
                continue
            h = np.load(p)
            w, mid, idx, pin = h[:, 0], h[:, 9], h[:, 5], h[:, 17]
            x = mid - w
            x /= np.linalg.norm(x, axis=-1, keepdims=True)
            y = pin - idx
            y = y - (y * x).sum(-1, keepdims=True) * x
            y /= np.linalg.norm(y, axis=-1, keepdims=True)
            out[(a, side)] = ((w + mid) / 2, np.stack([x, y, np.cross(x, y)], -1))
    return out


def _slerp_R(R0, R1, t):
    """поворот между R0 и R1 (3x3) на долю t"""
    from scipy.spatial.transform import Rotation, Slerp
    s = Slerp([0, 1], Rotation.from_matrix(np.stack([R0, R1])))
    return s([t]).as_matrix()[0]


def track(pos, rot, seen, hands, fps):
    F = len(pos)
    with np.errstate(all="ignore"):
        # выбросы: скачок > 0.5 м за кадр туда-обратно
        sp = np.where(seen)[0]
        for k in range(1, len(sp) - 1):
            a_, b_, c_ = sp[k - 1], sp[k], sp[k + 1]
            if np.linalg.norm(pos[b_] - pos[a_]) > 500 and np.linalg.norm(pos[c_] - pos[a_]) < 200:
                seen[b_] = False
        holder = np.full((F, 2), -1, int)
        dist = np.full(F, np.inf)
        for key, (hp, _) in hands.items():
            d = np.linalg.norm(hp[:F] - pos, axis=-1)
            d = np.where(np.isfinite(d), d, np.inf)
            upd = seen & (d < dist) & (d < HOLD_DIST)
            dist = np.where(upd, d, dist)
            holder[upd] = key
        # сгладить «кто держит» (дрожание на границе) — держатель = большинство за 0.5 с
        k = max(1, int(fps / 4))
        hk = holder[:, 0] * 2 + holder[:, 1]
        for f in range(F):
            win = hk[max(0, f - k):f + k + 1]
            win = win[win >= 0]
            if len(win):
                v = np.bincount(win).argmax()
                holder[f] = (v // 2, v % 2)
        # пропуски
        out_p, out_R = pos.copy(), rot.copy()
        filled = np.zeros(F, bool)
        sp = np.where(seen)[0]
        if len(sp) == 0:
            return out_p, out_R, holder, filled
        f = 0
        while f < F:
            if seen[f]:
                f += 1
                continue
            g0 = f
            while f < F and not seen[f]:
                f += 1
            g1 = f  # первый видимый после пропуска (или F)
            prev = g0 - 1 if g0 > 0 else None
            nxt = g1 if g1 < F else None
            src = prev if prev is not None else nxt
            hkey = tuple(holder[src]) if src is not None else (-1, -1)
            long_gap = (g1 - g0) / fps > MAX_FILL_S
            if hkey[0] >= 0 and hkey in hands and not long_gap:
                hp, hR = hands[hkey]
                rels = []
                for s in (prev, nxt):
                    if s is not None and tuple(holder[s]) == hkey and np.isfinite(hp[s]).all():
                        rels.append((hR[s].T @ (pos[s] - hp[s]), hR[s].T @ rot[s]))
                if rels:
                    for t_ in range(g0, g1):
                        if not np.isfinite(hp[t_]).all():
                            continue
                        w = (t_ - g0 + 1) / (g1 - g0 + 1) if len(rels) == 2 else 0.0
                        rp = rels[0][0] * (1 - w) + rels[-1][0] * w
                        rR = _slerp_R(rels[0][1], rels[-1][1], w) if len(rels) == 2 else rels[0][1]
                        out_p[t_] = hp[t_] + hR[t_] @ rp
                        out_R[t_] = hR[t_] @ rR
                        filled[t_] = True
                        holder[t_] = hkey
                    continue
            # не в руке: лежит на месте (последнее/первое известное)
            for t_ in range(g0, g1):
                s = prev if prev is not None else nxt
                out_p[t_], out_R[t_] = pos[s], rot[s]
                filled[t_] = True
        # лёгкое сглаживание дрожания видимых кадров (положение)
        k = max(1, int(round(fps / 20)))
        if k >= 1 and F > 2 * k + 1:
            w = np.ones(2 * k + 1) / (2 * k + 1)
            pad = np.pad(out_p, ((k, k), (0, 0)), mode="edge")
            out_p = np.stack([np.convolve(pad[:, i], w, mode="valid") for i in range(3)], 1)
    return out_p, out_R, holder, filled


def process(multi, min_seen=0.02):
    rec = os.path.dirname(os.path.abspath(multi))
    vids = sorted(glob.glob(os.path.join(rec, "synchronized_videos", "*.mp4")))
    calib_p = (glob.glob(os.path.join(rec, "*camera_calibration*.toml")) + [None])[0]
    tp = os.path.join(multi, "tracks.npz")
    if not vids or not calib_p or not os.path.isfile(tp):
        return []
    from calibration_loader import load_calibration_toml
    calib = load_calibration_toml(calib_p)
    z = np.load(tp)
    F, fps = z["skeleton"].shape[1], float(z["fps"])
    marks = detect_2d(vids, os.path.join(multi, "props_2d.npz"), F)
    pdir = os.path.join(multi, "props")
    for old in glob.glob(os.path.join(pdir, "prop_*.npz")):
        os.remove(old)
    if not marks:
        return []
    ss = os.path.join(multi, "sync_sample.npy")
    sample = np.load(ss) if os.path.isfile(ss) else None
    hands = hand_frames(multi)
    os.makedirs(pdir, exist_ok=True)
    info = []
    t0, t1 = _trim(multi, F)
    for mid, m in sorted(marks.items()):
        if mid in BADGES:
            continue
        X, err = triangulate(_resample(m, sample)[:, t0:t1 + 1], calib)
        seen = np.isfinite(X[:, 0, 0])
        if seen.mean() < min_seen:
            continue
        edge = np.linalg.norm(X[:, 1] - X[:, 0], axis=-1)
        med = np.nanmedian(edge)
        seen &= np.abs(np.nan_to_num(edge, nan=1e9) - med) < 0.2 * med   # перекос квадрата — промах
        pos, rot = corners_to_pose(np.where(seen[:, None, None], X, 0))
        pos[~seen], rot[~seen] = np.nan, np.nan
        pos2, rot2, holder, filled = track(pos, rot, seen.copy(), hands, fps)
        np.savez(os.path.join(pdir, f"prop_{mid}.npz"), pos=pos2, rot=rot2, holder=holder, seen=seen,
                 filled=filled, marker_mm=med, fps=fps)
        hk = holder[holder[:, 0] >= 0]
        main = None
        if len(hk):
            v = np.bincount(hk[:, 0] * 2 + hk[:, 1]).argmax()
            main = [int(v // 2), "левой" if v % 2 == 0 else "правой"]
        info.append({"id": int(mid), "seen_pct": round(100 * seen.mean(), 1),
                     "filled_pct": round(100 * (filled & ~seen).mean(), 1),
                     "marker_mm": round(float(med), 1), "holder": main,
                     "err_px": round(float(np.nanmean(err[seen])), 2) if seen.any() else None})
        print(f"[6] предмет {mid}: метка видна {info[-1]['seen_pct']}% кадров, "
              f"остальное — по руке; размер метки {med:.0f} мм", flush=True)
    return info


def _trim(multi, F):
    p = os.path.join(multi, "edits.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            tr = json.load(fh).get("trim")
        if tr and tr[1] > tr[0]:
            return max(0, int(tr[0])), min(F - 1, int(tr[1]))
    return 0, F - 1


def _chest(sk):
    """середина груди по COCO-WholeBody (плечи 5,6, таз 11,12) — (F,3)"""
    with np.errstate(all="ignore"):
        sh, hp = np.nanmean(sk[:, [5, 6]], 1), np.nanmean(sk[:, [11, 12]], 1)
        c = sh * 0.65 + hp * 0.35
        return np.where(np.isfinite(c), c, sh)


def assign_badges(badge_pos, skel, fps):
    """badge_pos {id: (F,3)}, skel (A,F,133,3) -> perm (F,A): в строке f — какой след стоит на месте актёра a.
    Актёр с меткой BADGES[k] всегда на месте k; кадры без метки — по последнему (или следующему) кадру с ней."""
    A, F = skel.shape[:2]
    ids = [b for b in BADGES if b in badge_pos][:A]
    chest = np.stack([_chest(skel[a]) for a in range(A)])          # (A,F,3)
    own = np.full((len(ids), F), -1)
    for k, b in enumerate(ids):
        d = np.linalg.norm(chest - badge_pos[b][None], axis=-1)     # (A,F)
        d = np.where(np.isfinite(d), d, np.inf)
        best = np.argmin(d, 0)
        own[k] = np.where(d[best, np.arange(F)] < BADGE_DIST, best, -1)
    # дыры — держим последнее известное, начало — первым известным
    for k in range(len(ids)):
        last = -1
        for f in range(F):
            if own[k, f] >= 0:
                last = own[k, f]
            else:
                own[k, f] = last
        first = next((x for x in own[k] if x >= 0), -1)
        own[k][own[k] < 0] = first
    perm = np.tile(np.arange(A), (F, 1))
    for f in range(F):
        used, row = set(), [-1] * A
        for k in range(len(ids)):
            t = own[k, f]
            if t >= 0 and t not in used:
                row[k] = t
                used.add(t)
        rest = [t for t in range(A) if t not in used]
        for a in range(A):
            if row[a] < 0:
                row[a] = rest.pop(0)
        perm[f] = row
    return perm, ids


def order_by_badges(multi, tracks, fps):
    """Порядок актёров по меткам на груди (если они есть в кадре). -> (tracks, info или None)"""
    rec = os.path.dirname(os.path.abspath(multi))
    vids = sorted(glob.glob(os.path.join(rec, "synchronized_videos", "*.mp4")))
    calib_p = (glob.glob(os.path.join(rec, "*camera_calibration*.toml")) + [None])[0]
    sk = tracks["skeleton"]
    if not vids or not calib_p or sk.shape[0] == 0:
        return tracks, None
    from calibration_loader import load_calibration_toml
    calib = load_calibration_toml(calib_p)
    F = sk.shape[1]
    marks = detect_2d(vids, os.path.join(multi, "props_2d.npz"), F)
    ss = os.path.join(multi, "sync_sample.npy")
    sample = np.load(ss) if os.path.isfile(ss) else None
    pos = {}
    for b in BADGES:
        if b in marks:
            X, _ = triangulate(_resample(marks[b], sample), calib)
            c = X.mean(1)
            if np.isfinite(c[:, 0]).mean() > 0.02:
                pos[b] = c
    if not pos:
        return tracks, None
    perm, ids = assign_badges(pos, sk, fps)
    A = sk.shape[0]
    out = {k: np.stack([v[perm[:, a], np.arange(F)] for a in range(A)]) for k, v in tracks.items()}
    info = [{"actor": k, "id": int(b), "seen_pct": round(100 * float(np.isfinite(pos[b][:, 0]).mean()), 1)}
            for k, b in enumerate(ids)]
    return out, info


def print_markers(ids, out_dir, size_px=800):
    d = cv2.aruco.getPredefinedDictionary(DICT)
    os.makedirs(out_dir, exist_ok=True)
    for i in ids:
        img = cv2.aruco.generateImageMarker(d, int(i), size_px)
        img = cv2.copyMakeBorder(img, 100, 160, 100, 100, cv2.BORDER_CONSTANT, value=255)
        label = f"ACTOR {int(i) - BADGES[0] + 1}  (#{i}, na grud)" if int(i) in BADGES else f"PROP #{i}  (5x5)"
        cv2.putText(img, label, (100, img.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
        cv2.imwrite(os.path.join(out_dir, f"marker_{i}.png"), img)
    return out_dir


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--print":
        print(print_markers(sys.argv[2:] or [0, 1, 2, 3, *BADGES], os.path.join(HERE, "markers")))
    else:
        print(json.dumps(process(sys.argv[1]), ensure_ascii=False, indent=1))
