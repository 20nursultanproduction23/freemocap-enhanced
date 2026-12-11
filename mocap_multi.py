"""
mocap_multi.py — одна команда: видео нескольких камер -> отдельный 3D-скелет каждого актёра.

    python mocap_multi.py <папка_записи> [--actors 2] [--device cuda] [--max-frames N]

Папка записи — как у FreeMoCap: synchronized_videos/*.mp4 и *_camera_calibration.toml рядом
(или путь через --calib). На выходе:

    <папка_записи>/multi_actor/actor_0/output_data/...   — для каждого актёра в виде записи FreeMoCap
    (mediapipe_body_3d_xyz.npy, руки, лицо, центр масс, ошибки), чтобы дополнение FreeMoCap для Blender
    строило по ним кости как по обычной записи одного человека.
    <папка_записи>/multi_actor/report.json — отчёт: сколько кадров виден каждый, ошибка в пикселях.

Шаги:
  1. Поиск людей и 133 точек на каждом кадре каждой камеры (RTMPose через rtmlib). Кэш detections.npz —
     повторный запуск не считает заново.
  2. Снятие искажения объектива с точек (в калибровке есть коэффициенты — раньше они не учитывались).
  3. Кто есть кто между камерами (CrossViewAssociator) и между кадрами (TemporalTracker).
  4. Сведение в 3D по каждому актёру: взвешенный DLT, слабые точки отбрасываются, камера с большим
     промахом выкидывается и точка пересчитывается.
  5. Чистка (дрожание, длины костей, пол) — существующий конвейер process_multi_actor.
  6. Перевод 133 точек в раскладку MediaPipe (33 тела + 21 + 21 руки + 478 лица) и запись папок.
"""
import argparse
import glob
import json
import os
import sys
import time

import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from calibration_loader import load_calibration_toml  # noqa: E402
from multiperson_detector import PersonDetection, RTMPOSE_SEGMENTS, NUM_KEYPOINTS  # noqa: E402

# ---------------------------------------------------------------------------------------------
# 1. ОБНАРУЖЕНИЕ
# ---------------------------------------------------------------------------------------------


def make_wholebody(device, mode):
    from rtmlib import Wholebody
    from rtmlib.tools import base as _rb
    # DirectML (видеокарта через DirectX 12, пакет onnxruntime-directml) — rtmlib о нём не знает, добавляем
    _rb.RTMLIB_SETTINGS["onnxruntime"]["dml"] = "DmlExecutionProvider"
    return Wholebody(mode=mode, backend="onnxruntime", device=device)


def detect_all(videos, device, mode, max_frames, cache_path):
    """[cam][frame] -> (bboxes (n,4), kpts (n,133,3)). YOLOX считается один раз на кадр."""
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        if list(z["videos"]) == [os.path.basename(v) for v in videos] and int(z["max_frames"]) == (max_frames or -1):
            print(f"[1] обнаружение: беру из кэша {cache_path}")
            return z["dets"].tolist(), float(z["fps"])
    wb = make_wholebody(device, mode)
    caps = [cv2.VideoCapture(v) for v in videos]
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    n = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    if max_frames:
        n = min(n, max_frames)
    dets = [[None] * n for _ in videos]
    t0 = time.time()
    for f in range(n):
        for ci, cap in enumerate(caps):
            ok, img = cap.read()
            if not ok:
                dets[ci][f] = (np.zeros((0, 4)), np.zeros((0, NUM_KEYPOINTS, 3)))
                continue
            bboxes = wb.det_model(img)
            if bboxes is None or len(bboxes) == 0:
                dets[ci][f] = (np.zeros((0, 4)), np.zeros((0, NUM_KEYPOINTS, 3)))
                continue
            kp, sc = wb.pose_model(img, bboxes=bboxes)
            dets[ci][f] = (np.asarray(bboxes, np.float64)[:len(kp)], np.concatenate([kp, sc[..., None]], -1).astype(np.float64))
        if f % 25 == 0:
            el = time.time() - t0
            print(f"[1] кадр {f}/{n}  {el:.0f} с, осталось ~{el / (f + 1) * (n - f - 1):.0f} с", flush=True)
    for c in caps:
        c.release()
    obj = np.empty((len(videos), n), dtype=object)
    for ci in range(len(videos)):
        for f in range(n):
            obj[ci, f] = dets[ci][f]
    np.savez(cache_path, dets=obj, videos=np.array([os.path.basename(v) for v in videos]), fps=fps,
             max_frames=max_frames or -1)
    return dets, fps


# ---------------------------------------------------------------------------------------------
# 2. СНЯТИЕ ИСКАЖЕНИЯ ОБЪЕКТИВА
# ---------------------------------------------------------------------------------------------


def undistort_dets(dets, calib, body_conf):
    """В PersonDetection с точками без искажения (в пикселях той же камеры, P=K)."""
    out = []
    for ci, cam in enumerate(dets):
        K, D = calib["camera_matrices"][ci], calib["distortions"][ci]
        cam_out = []
        for bboxes, kpts in cam:
            frame = []
            for pi in range(len(kpts)):
                k = kpts[pi].copy()
                if np.mean(k[:17, 2]) < body_conf:
                    continue
                if np.any(D):
                    k[:, :2] = cv2.undistortPoints(k[:, :2].reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
                segs = {name: k[a:b].copy() for name, (a, b) in RTMPOSE_SEGMENTS.items()}
                frame.append(PersonDetection(person_id=len(frame), bbox=bboxes[pi].copy(), keypoints_133=k,
                                             confidence=float(np.mean(k[:17, 2])), segments=segs))
            cam_out.append(frame)
        out.append(cam_out)
    return out


# ---------------------------------------------------------------------------------------------
# 4. СВЕДЕНИЕ В 3D: взвешенный DLT с выбросом плохой камеры
# ---------------------------------------------------------------------------------------------


def dlt(P, uv, w):
    """P (c,3,4), uv (c,2), w (c,) -> (3,)"""
    A = np.concatenate([w[:, None] * (uv[:, :1] * P[:, 2] - P[:, 0]), w[:, None] * (uv[:, 1:] * P[:, 2] - P[:, 1])], 0)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    return X[:3] / X[3]


def reproj(P, X):
    h = P @ np.append(X, 1.0)
    return h[:, :2] / h[:, 2:3], h[:, 2]


def robust_point(P, uv, sc, conf, max_err):
    use = np.where(sc >= conf)[0]
    while len(use) >= 2:
        X = dlt(P[use], uv[use], np.sqrt(sc[use]))
        pr, depth = reproj(P[use], X)
        err = np.linalg.norm(pr - uv[use], axis=1)
        if np.all(depth > 0) and err.max() <= max_err:
            return X, float(err.mean()), len(use)
        if len(use) == 2:
            break
        use = np.delete(use, int(np.argmax(np.where(depth > 0, err, 1e9))))
    return None, np.nan, 0


def triangulate_actors(dets, frame_assocs, temporal, calib, conf, max_err):
    P = np.stack([K @ E for K, E in zip(calib["camera_matrices"], calib["extrinsic_matrices"])])
    ncam, nf = len(dets), len(frame_assocs)
    ids = sorted({pid for ta in temporal for pid in ta.persistent_to_local})
    res = {}
    for pid in ids:
        sk = np.full((nf, NUM_KEYPOINTS, 3), np.nan)
        er = np.full((nf, NUM_KEYPOINTS), np.nan)
        ncams = np.zeros((nf, NUM_KEYPOINTS), np.int8)
        for f in range(nf):
            lid = temporal[f].persistent_to_local.get(pid)
            if lid is None or lid not in frame_assocs[f].actor_memberships:
                continue
            uv = np.full((ncam, NUM_KEYPOINTS, 2), np.nan)
            sc = np.zeros((ncam, NUM_KEYPOINTS))
            for ci, person in frame_assocs[f].actor_memberships[lid]:
                if ci < ncam and person < len(dets[ci][f]):
                    k = dets[ci][f][person].keypoints_133
                    uv[ci], sc[ci] = k[:, :2], k[:, 2]
            for j in range(NUM_KEYPOINTS):
                X, e, nc = robust_point(P, uv[:, j], sc[:, j], conf, max_err)
                if X is not None:
                    sk[f, j], er[f, j], ncams[f, j] = X, e, nc
        res[pid] = dict(skeleton=sk, error=er, ncams=ncams)
    return res


GAP_CUT_S = 0.3
GOOD_BODY_PTS = 10      # кадр надёжен для слежения, если в 3D собрано столько точек тела из 17


def _good(sk):
    return np.isfinite(sk[:, :17, 0]).sum(1) >= GOOD_BODY_PTS


def _pelvis(sk):
    p = np.nanmean(sk[:, [11, 12]], axis=1) if sk.shape[0] else sk
    sh = np.nanmean(sk[:, [5, 6]], axis=1)
    return np.where(np.isfinite(p), p, sh)


def split_jumps(tri, fps, base=400.0, max_speed=2500.0):
    """След, у которого таз прыгает дальше, чем человек может пробежать (400 мм + 2.5 м/с), — это трекер
    перескочил на другого человека (обычно когда первого заслонили, а рядом входит новый). Режем на куски;
    куски потом склеивает stitch_tracks по тому, кто где стоял."""
    import warnings
    out, nid, n_cut = {}, (max(tri) + 1 if tri else 0), 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pid, t in tri.items():
            pel = _pelvis(t["skeleton"])
            vis = np.where(np.isfinite(pel[:, 0]) & _good(t["skeleton"]))[0]
            # разрез: скачок таза быстрее человека ИЛИ перерыв длиннее GAP_CUT_S — после перерыва кусок
            # не продолжаем вслепую, его заново раздаст склейка (ближайший по месту кусок побеждает)
            cuts = [int(b) for a, b in zip(vis[:-1], vis[1:])
                    if np.linalg.norm(pel[b] - pel[a]) > base + max_speed * (b - a) / fps or (b - a) > GAP_CUT_S * fps]
            if cuts and os.environ.get("MOCAP_DEBUG"):
                print(f"    след {pid}: разрезы {cuts}", flush=True)
            if not cuts:
                out[pid] = t
                continue
            n_cut += len(cuts)
            edges = [0] + cuts + [len(pel)]
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                piece = {}
                for key, v in t.items():
                    if isinstance(v, np.ndarray) and v.shape[:1] == pel.shape[:1]:
                        w = np.full_like(v, np.nan) if v.dtype.kind == "f" else np.zeros_like(v)
                        w[a:b] = v[a:b]
                        piece[key] = w
                    else:
                        piece[key] = v
                out[pid if k == 0 else nid] = piece
                if k:
                    nid += 1
    return out, n_cut


def stitch_tracks(tri, fps, max_speed=2500.0, base_dist=600.0, max_gap_s=2.0):
    """Склейка обрывков: трекер теряет актёра (заслонили, вышел из кадра) и заводит новый след.
    Обрывки, которые не пересекаются по времени и стыкуются в 3D (таз рядом с учётом скорости), — один человек."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        info = {}
        for pid, t in tri.items():
            pel = _pelvis(t["skeleton"])
            vis = np.isfinite(pel[:, 0]) & _good(t["skeleton"])     # по обрывкам из 3-6 точек не склеиваем
            if vis.sum() == 0:
                vis = np.isfinite(pel[:, 0])
            if vis.sum() == 0:
                continue
            info[pid] = dict(pel=pel, vis=vis, any=np.isfinite(pel[:, 0]))
        merged = True
        while merged:
            merged = False
            ids = sorted(info, key=lambda p: -info[p]["vis"].sum())
            best = None
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    va, vb = info[a]["vis"], info[b]["vis"]
                    if (va & vb).sum() > 2 or (info[a]["any"] & info[b]["any"]).sum() > max(2, 0.5 * min(va.sum(), vb.sum())):
                        continue
                    fa, fb = np.where(va)[0], np.where(vb)[0]
                    # ближайшие по времени концы
                    cands = []
                    for x, y in ((fa[fa < fb[0]], fb[0]), (fb[fb < fa[0]], fa[0])):
                        if len(x):
                            cands.append((x[-1], y))
                    if fa[0] < fb[0] < fa[-1] or fb[0] < fa[0] < fb[-1]:  # вперемешку — стыки внутри
                        for y in (fb[0], fa[0]):
                            src = fa if y == fb[0] else fb
                            x = src[src < y]
                            if len(x):
                                cands.append((x[-1], y))
                    for x, y in cands:
                        gap = (y - x) / fps
                        if gap > max_gap_s:
                            continue
                        pa = info[a]["pel"][x] if va[x] else info[b]["pel"][x]
                        pb = info[b]["pel"][y] if vb[y] else info[a]["pel"][y]
                        d = np.linalg.norm(pa - pb)
                        if d < base_dist + max_speed * gap and (best is None or d < best[0]):
                            best = (d, a, b)
            if best:
                _, a, b = best
                if os.environ.get("MOCAP_DEBUG"):
                    fa_, fb_ = np.where(info[a]["vis"])[0], np.where(info[b]["vis"])[0]
                    print(f"    склейка {a}[{fa_[0]}..{fa_[-1]}] + {b}[{fb_[0]}..{fb_[-1]}], стык {best[0]:.0f} мм", flush=True)
                ta, tb = tri[a], tri[b]
                take = info[b]["vis"] | (info[b]["any"] & ~info[a]["vis"])   # надёжные кадры b важнее ненадёжных a
                for k in ("skeleton", "error", "ncams"):
                    ta[k][take] = tb[k][take]
                info[a]["vis"] = info[a]["vis"] | info[b]["vis"]
                info[a]["any"] = info[a]["any"] | info[b]["any"]
                info[a]["pel"] = _pelvis(ta["skeleton"])
                del info[b], tri[b]
                merged = True
    return tri


# ---------------------------------------------------------------------------------------------
# 6. РАСКЛАДКА MEDIAPIPE И ЗАПИСЬ
# ---------------------------------------------------------------------------------------------
F0, LH0, RH0 = 23, 91, 112  # начало лица (68 точек), левой и правой руки в COCO-WholeBody
# MediaPipe 33 тела <- COCO-WholeBody 133 (лево/право — самого человека)
MP_BODY = [0, F0 + 42, 1, F0 + 45, F0 + 39, 2, F0 + 36, 3, 4, F0 + 54, F0 + 48, 5, 6, 7, 8, 9, 10,
           LH0 + 17, RH0 + 17, LH0 + 5, RH0 + 5, LH0 + 2, RH0 + 2, 11, 12, 13, 14, 15, 16, 19, 22, 17, 20]
N_FACE_MP = 478


def to_mediapipe(sk):
    f = sk.shape[0]
    body = sk[:, MP_BODY]
    lh, rh = sk[:, LH0:LH0 + 21], sk[:, RH0:RH0 + 21]
    face = np.full((f, N_FACE_MP, 3), np.nan)
    return body, rh, lh, face


def anatomical(full553):
    try:
        import freemocap  # noqa: F401  (сначала сам пакет — иначе круговой импорт и центр масс не считается)
        from skellytracker.trackers.mediapipe_tracker.mediapipe_model_info import MediapipeModelInfo as MI
        from freemocap.core_processes.post_process_skeleton_data.create_skeleton import create_skeleton_model
        from freemocap.core_processes.post_process_skeleton_data.calculate_center_of_mass import \
            calculate_center_of_mass_from_skeleton
        skel = create_skeleton_model(actual_markers=MI.landmark_names, segment_connections=MI.segment_connections,
                                     virtual_markers=MI.virtual_markers_definitions, joint_hierarchy=MI.joint_hierarchy,
                                     center_of_mass_info=MI.center_of_mass_definitions,
                                     num_tracked_points=MI.num_tracked_points)
        skel.integrate_freemocap_3d_data(full553)
        seg, tot = calculate_center_of_mass_from_skeleton(skeleton=skel)
        return seg, tot
    except Exception as e:  # центр масс не обязателен
        print(f"    центр масс не посчитан: {e}")
        b = full553[:, [11, 12, 23, 24]]
        tot = np.nanmean(b, axis=1)
        return np.repeat(tot[:, None], 14, 1), tot


def to_mp553(sk):
    body, rh, lh, face = to_mediapipe(sk)
    return np.concatenate([body, rh, lh, face], 1)


def fill_time(arr):
    """Дыры по времени: между кадрами — по прямой, в начале и конце — держим ближайший кадр.
    Blender-дополнение FreeMoCap ломает кости на NaN (вырожденная матрица при выгрузке BVH)."""
    out = arr.copy()
    f = np.arange(arr.shape[0])
    for j in range(arr.shape[1]):
        ok = np.isfinite(arr[:, j]).all(1)
        if ok.all() or not ok.any():
            continue
        for k in range(3):
            out[:, j, k] = np.interp(f, f[ok], arr[ok, j, k])
    return out


def _forearm_basis(el, wr, lsh, rsh):
    x = wr - el
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    t = rsh - lsh
    y = np.cross(x, t)
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)
    return np.stack([x, y, np.cross(x, y)], -1)          # (F,3,3) столбцы — оси


def attach_hands(full, raw=None):
    """Кисть, которую камеры не видели, раньше дорисовывалась по времени отдельно от тела и «отрывалась» от
    запястья на десятки сантиметров. Теперь пропуски кисти заполняются в осях предплечья: форма кисти берётся
    из ближайших кадров, где она была видна, а сама кисть идёт за запястьем и поворачивается с предплечьем.
    full — (F,553,3), тело уже заполнено по времени."""
    out = full.copy()
    for h0, el, wr in ((33, 14, 16), (54, 13, 15)):     # правая, левая
        hand = full[:, h0:h0 + 21]
        B = _forearm_basis(full[:, el], full[:, wr], full[:, 11], full[:, 12])
        okB = np.isfinite(B).all((1, 2))
        local = np.einsum("fji,fnj->fni", np.where(okB[:, None, None], B, 0), hand - full[:, None, wr])
        local[~okB] = np.nan
        seen = np.isfinite(local).all(-1)              # (F,21)
        if raw is not None:                            # дорисованное чисткой по времени — не «видно»
            seen &= np.isfinite(raw[:, h0:h0 + 21]).all(-1)
        root = np.linalg.norm(hand[:, 0] - full[:, wr], axis=-1)
        seen &= (np.nan_to_num(root, nan=1e9) < 120.0)[:, None]   # кисть не от этого запястья — промах
        if not seen.any():
            continue
        if not seen.any():
            continue
        # форма кисти в осях предплечья: у видимых кадров — своя, у пропусков — по соседним видимым
        local[~seen] = np.nan
        local = fill_time(local)
        recon = full[:, None, wr] + np.einsum("fij,fnj->fni", B, local)
        miss = ~seen & okB[:, None]
        out[:, h0:h0 + 21] = np.where(miss[..., None], recon, hand)
    return out


def finalize_actor(full, raw553, fps=30.0):
    """После чистки: промахи суставов, дорисовка пропусков с длинами костей, кисти за запястьем, пальцы.
    full — (F,553,3) после чистки в раскладке MediaPipe, raw553 — то же до чистки."""
    _orig_hands = np.array(full[:, 33:75], copy=True)
    full = np.array(full, copy=True)
    # промахи: кость руки/ноги длиннее или короче своей обычной длины в полтора раза — сустав не тот
    seen = np.isfinite(raw553[:, :33]).all(-1)                          # что камеры видели на самом деле
    for pa, ch in ((11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)):
        L = np.linalg.norm(full[:, ch] - full[:, pa], axis=-1)
        both = seen[:, pa] & seen[:, ch] & np.isfinite(L)
        # обычная длина — только по увиденным кадрам: дорисованные/удержанные (до входа человека) её врут
        med = np.median(L[both]) if both.sum() >= 5 else (np.nanmedian(L) if np.isfinite(L).any() else np.nan)
        if np.isfinite(med):
            full[np.abs(np.nan_to_num(L, nan=med) - med) > 0.5 * med, ch] = np.nan
    gap = np.isnan(full).any(-1) | np.isnan(raw553).any(-1)             # чего камеры не дали — дорисовано
    full[:, :33] = fill_legs(full[:, :33], seen & ~np.isnan(full[:, :33]).any(-1), fps)
    full = fill_time(np.concatenate([full[:, :33], np.full_like(full[:, 33:75], np.nan), full[:, 75:]], 1))
    if gap[:, :33].any():
        # по прямой между двумя далёкими позами кости тянутся — в дорисованных кадрах ставим длины костей
        from bone_length_constraint import enforce_rigid_bones_bfs
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            fixed = enforce_rigid_bones_bfs(full, max_correction_fraction=0.80, filled_mask=gap)
        rows = gap[:, :33].any(1)                     # кадр с дорисованным суставом — берём выправленный целиком
        full[rows, :33] = fixed[rows, :33]
        # локоть/колено дорисованы, а кисть/стопа настоящие: ставим средний сустав так, чтобы обе кости
        # сохранили длину и кисть осталась там, где её видели камеры
        from contacts import _two_bone
        for r, m_, e in ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)):
            meas = ~gap[:, r] & ~gap[:, m_] & ~gap[:, e]
            if meas.sum() < 3:
                continue
            l1 = np.median(np.linalg.norm(full[meas, m_] - full[meas, r], axis=-1))
            l2 = np.median(np.linalg.norm(full[meas, e] - full[meas, m_], axis=-1))
            sel = gap[:, m_] & ~gap[:, e]
            if sel.any():
                full[sel, m_] = _two_bone(full[sel, r], full[sel, m_], full[sel, e], l1, l2)
    full[:, 33:75] = attach_hands(np.concatenate([full[:, :33], _orig_hands, full[:, 75:]], 1), raw553)[:, 33:75]
    try:
        import fingers
        full[:, 33:54] = fingers.steady_hand(full[:, 33:54], fps)
        full[:, 54:75] = fingers.steady_hand(full[:, 54:75], fps)
    except Exception as e:
        print(f"    пальцы не выправлены: {e}")
    return full


SHIN_RATIO = (0.72, 1.4)   # голень к бедру у людей ~1.0; 0.45 — распознавание поставило лодыжку на край кадра
# COCO-133: бедро 11/12, колено 13/14, лодыжка 15/16, стопа: левая 17-19, правая 20-22
_LEGS = ((11, 13, 15, (17, 18, 19)), (12, 14, 16, (20, 21, 22)))


def reject_bad_legs(sk):
    """sk (F,133,3) на месте: лодыжка и стопа, дающие голень неправдоподобной длины, — NaN. -> сколько выброшено"""
    n = 0
    for hip, knee, ank, foot in _LEGS:
        th = np.linalg.norm(sk[:, knee] - sk[:, hip], axis=-1)
        if np.isfinite(th).sum() < 5:
            continue
        thigh = np.nanmedian(th)
        sh = np.linalg.norm(sk[:, ank] - sk[:, knee], axis=-1)
        bad = np.isfinite(sh) & ((sh < SHIN_RATIO[0] * thigh) | (sh > SHIN_RATIO[1] * thigh))
        sk[bad, ank] = np.nan
        for j in foot:
            sk[bad, j] = np.nan
        n += int(bad.sum())
    return n


LEG_TRUST_S = 0.3


def fill_legs(full, seen, fps=30.0):
    """невидимые лодыжки и стопы — от колена (лодыжки) и от лодыжки (стопы): смещение от родителя тянем по времени
    между увиденными кадрами; если ни разу не видели — голень вниз длиной с бедро. full (F,553|33,3) MediaPipe."""
    full = np.array(full, copy=True)
    up = np.nanmean((full[:, 11] + full[:, 12]) / 2 - (full[:, 23] + full[:, 24]) / 2, 0)
    if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-6:
        return full
    up = up / np.linalg.norm(up)
    fr = np.arange(len(full))
    for hip, knee, ank, feet_ in ((23, 25, 27, (29, 31)), (24, 26, 28, (30, 32))):
        thigh = np.nanmedian(np.linalg.norm(full[:, knee] - full[:, hip], axis=-1))
        for pa, ch in [(knee, ank)] + [(ank, f) for f in feet_]:
            off = full[:, ch] - full[:, pa]
            ok = seen[:, ch] & seen[:, pa] & np.isfinite(off).all(1)
            need = ~seen[:, ch] & np.isfinite(full[:, pa]).all(1)
            if not need.any():
                continue
            prior = np.tile(-up * thigh * 1.03, (len(full), 1)) if ch == ank and np.isfinite(thigh) else None   # стоит: голень вниз
            if ok.sum() >= 2:
                o = np.stack([np.interp(fr, fr[ok], off[ok, k]) for k in range(3)], 1)
                if prior is not None:
                    # чем дальше от увиденного кадра, тем меньше верим старому направлению голени
                    idx = np.where(ok)[0]
                    pos = np.clip(np.searchsorted(idx, fr), 1, len(idx) - 1)
                    d = np.minimum(np.abs(fr - idx[pos - 1]), np.abs(fr - idx[pos]))
                    w = np.exp(-d / max(1.0, LEG_TRUST_S * fps))[:, None]
                    o = w * o + (1 - w) * prior
            elif prior is not None:
                o = prior
            else:
                continue
            full[need, ch] = full[need, pa] + o[need]
    return full


ABSENT_S = 2.0        # дольше не видно ни одной камерой — человек вышел (а не просто заслонён)
PRESENT_MARGIN_S = 0.3


def presence(sk, fps):
    """(F,133,3) сырой 3D -> (F,) bool: человек в кадре. До первого появления, после ухода и в долгих
    отсутствиях — нет (чистка там держит позу, и без этой метки «человек» стоял бы замершим в пустой комнате)."""
    seen = np.isfinite(sk[:, :17, 0]).sum(1) >= 5
    F = len(seen)
    out = np.zeros(F, bool)
    if not seen.any():
        return out
    m = int(round(PRESENT_MARGIN_S * fps))
    idx = np.where(seen)[0]
    a = idx[0]
    for prev, cur in zip(idx[:-1], idx[1:]):
        if cur - prev > ABSENT_S * fps:
            out[max(0, a - m):prev + m + 1] = True
            a = cur
    out[max(0, a - m):idx[-1] + m + 1] = True
    return out


def present_runs(p, fps):
    r, a = [], None
    for f in range(len(p) + 1):
        if f < len(p) and p[f]:
            a = f if a is None else a
        elif a is not None:
            r.append([round(a / fps, 2), round((f - 1) / fps, 2)])
            a = None
    return r


def save_actor(folder, full, err, raw553):
    """full — (F,553,3) готовое (finalize_actor), raw553 — до чистки, err — (F,133) ошибки."""
    out = os.path.join(folder, "output_data")
    os.makedirs(os.path.join(out, "raw_data"), exist_ok=True)
    os.makedirs(os.path.join(out, "center_of_mass"), exist_ok=True)
    full = fill_time(full)
    body, rh, lh, face = full[:, :33], full[:, 33:54], full[:, 54:75], full[:, 75:]
    e133 = np.where(np.isfinite(err), err, np.nan)
    eb = e133[:, MP_BODY]
    efull = np.concatenate([eb, e133[:, RH0:RH0 + 21], e133[:, LH0:LH0 + 21], np.full((len(full), N_FACE_MP), np.nan)], 1)
    np.save(os.path.join(out, "mediapipe_body_3d_xyz.npy"), body)
    np.save(os.path.join(out, "mediapipe_right_hand_3d_xyz.npy"), rh)
    np.save(os.path.join(out, "mediapipe_left_hand_3d_xyz.npy"), lh)
    np.save(os.path.join(out, "mediapipe_face_3d_xyz.npy"), face)
    np.save(os.path.join(out, "mediaPipeSkel_3d_body_hands_face.npy"), full)
    np.save(os.path.join(out, "raw_data", "mediapipe3dData_numFrames_numTrackedPoints_spatialXYZ.npy"), raw553)
    np.save(os.path.join(out, "raw_data", "mediapipe3dData_numFrames_numTrackedPoints_reprojectionError.npy"), efull)
    seg, tot = anatomical(full)
    np.save(os.path.join(out, "center_of_mass", "segmentCOM_frame_joint_xyz.npy"), seg)
    np.save(os.path.join(out, "center_of_mass", "total_body_center_of_mass_xyz.npy"), tot)


# ---------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--actors", type=int, default=0, help="сколько актёров оставить (0 = все найденные)")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / dml")
    ap.add_argument("--mode", default="performance", help="performance (точнее) / balanced / lightweight")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--body-conf", type=float, default=0.3)
    ap.add_argument("--point-conf", type=float, default=0.3)
    ap.add_argument("--max-reproj", type=float, default=25.0, help="пикселей; дальше — камера выкидывается")
    ap.add_argument("--epipolar", type=float, default=50.0)
    ap.add_argument("--no-clean", action="store_true", help="без чистки (сырой 3D)")
    ap.add_argument("--no-sync", action="store_true", help="не выравнивать камеры по времени (вспышка / время кадров)")
    ap.add_argument("--rebuild", action="store_true", help="без поиска людей: применить правки (edits.json) и пересобрать")
    a = ap.parse_args()

    rec = os.path.abspath(a.recording)
    if a.rebuild:
        outdir = os.path.join(rec, "multi_actor")
        if not os.path.isfile(os.path.join(outdir, "tracks.npz")):
            sys.exit("нет tracks.npz — сначала обычная обработка")
        print("[5] пересборка с правками...", flush=True)
        finish(outdir, clean=not a.no_clean)
        return
    vids = sorted(glob.glob(os.path.join(rec, "synchronized_videos", "*.mp4")))
    calib_path = a.calib or (glob.glob(os.path.join(rec, "*camera_calibration*.toml")) + [None])[0]
    if not calib_path:
        last = os.path.join(os.path.expanduser("~"), "freemocap_data", "logs_info_and_settings", "last_successful_calibration.toml")
        calib_path = last if os.path.exists(last) else None
    if not vids or not calib_path:
        sys.exit("нужны synchronized_videos/*.mp4 и файл калибровки *.toml")
    calib = load_calibration_toml(calib_path)
    if a.device == "auto":
        import onnxruntime
        prov = onnxruntime.get_available_providers()
        a.device = "cuda" if "CUDAExecutionProvider" in prov else ("dml" if "DmlExecutionProvider" in prov else "cpu")
    print(f"[0] считаю на: {'видеокарте' if a.device in ('cuda', 'dml') else 'процессоре'} ({a.device})", flush=True)
    if len(calib["camera_matrices"]) != len(vids):
        sys.exit(f"камер в калибровке {len(calib['camera_matrices'])}, видео {len(vids)}")
    outdir = os.path.join(rec, "multi_actor")
    os.makedirs(outdir, exist_ok=True)
    print(f"камер: {len(vids)}, калибровка: {os.path.basename(calib_path)}", flush=True)

    raw, fps = detect_all(vids, a.device, a.mode, a.max_frames, os.path.join(outdir, "detections.npz"))
    sync_info = {"source": []}
    if os.path.isfile(os.path.join(outdir, "sync_sample.npy")):
        os.remove(os.path.join(outdir, "sync_sample.npy"))
    if not a.no_sync:
        import sync_cameras
        ts = sync_cameras.load_timestamps(rec, vids)
        flash = sync_cameras.find_flash(vids)
        sample, sync_info = sync_cameras.sample_positions(len(raw[0]), len(vids), ts, flash, fps)
        if sync_info["source"] and np.abs(sample - np.arange(sample.shape[1])).max() > 0.02:
            raw = sync_cameras.resample_dets(raw, sample)
            np.save(os.path.join(outdir, "sync_sample.npy"), sample)  # для предметов — тот же сдвиг по времени
            print(f"[2] камеры выровнены по времени ({', '.join(sync_info['source'])}): опоздание камер "
                  f"{', '.join(f'{x:+.0f}' for x in sync_info['offset_ms'])} мс", flush=True)
        else:
            print("[2] выравнивание камер по времени: нет данных (ни времени кадров, ни вспышки) — как есть", flush=True)
    dets = undistort_dets(raw, calib, a.body_conf)
    nf = len(dets[0])
    print(f"[2] искажение объектива снято, кадров {nf}, fps {fps:.1f}", flush=True)

    from cross_view_association import CrossViewAssociator
    from temporal_tracker import TemporalTracker
    assoc = CrossViewAssociator(camera_matrices=calib["camera_matrices"], extrinsic_matrices=calib["extrinsic_matrices"],
                                image_sizes=calib["image_sizes"], max_epipolar_distance=a.epipolar)
    fas = [assoc.associate_frame([dets[c][f] for c in range(len(dets))], frame_idx=f) for f in range(nf)]
    tas = TemporalTracker().track(fas, per_camera_per_frame_detections=dets)
    print(f"[3] сопоставление: актёров на кадр в среднем {np.mean([fa.num_actors for fa in fas]):.2f}", flush=True)

    tri = triangulate_actors(dets, fas, tas, calib, a.point_conf, a.max_reproj)
    tri, n_cut = split_jumps(tri, fps)
    if n_cut:
        print(f"[4] следы разрезаны на перерывах и скачках: {n_cut} мест (склейка соберёт заново)", flush=True)
    n_raw = len(tri)
    tri = stitch_tracks(tri, fps)
    print(f"[4] склейка обрывков: {n_raw} -> {len(tri)}", flush=True)
    order = sorted(tri, key=lambda p: -np.isfinite(tri[p]["skeleton"][:, :17, 0]).sum())
    # призраки: след, где тело почти не собралось в 3D (меньше 5% кадров и меньше секунды) — не актёр
    keep = max(fps, 0.05 * nf)
    order = [p for p in order if np.isfinite(tri[p]["skeleton"][:, :17, 0]).any(1).sum() >= min(keep, nf)]
    if a.actors:
        order = order[:a.actors]
    print(f"[4] 3D: следов {len(tri)}, оставлено {len(order)}", flush=True)

    tracks = {k: np.stack([tri[p][k] for p in order]) if order else np.zeros((0, nf, NUM_KEYPOINTS))
              for k in ("skeleton", "error", "ncams")}
    np.savez(os.path.join(outdir, "tracks.npz"), track_ids=np.array(order), fps=fps, cameras=len(vids), **tracks)
    with open(os.path.join(outdir, "sync.json"), "w", encoding="utf-8") as fh:
        json.dump(sync_info, fh, ensure_ascii=False)
    finish(outdir, clean=not a.no_clean)


# ---------------------------------------------------------------------------------------------
# 7. РУЧНЫЕ ПРАВКИ И ЗАПИСЬ: tracks.npz (сырой 3D по актёрам) + edits.json -> папки актёров
# ---------------------------------------------------------------------------------------------


def load_edits(outdir):
    p = os.path.join(outdir, "edits.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {"swaps": []}


def apply_swaps(tracks, swaps):
    """swaps: [{"frame": f, "a": i, "b": j}] — с кадра f и до конца актёры i и j меняются местами.
    Правки применяются в порядке действий: каждая — поверх того, что получилось после предыдущих."""
    out = {k: v.copy() for k, v in tracks.items()}
    n = out["skeleton"].shape[0]
    for sw in swaps:
        a_, b_, f = int(sw["a"]), int(sw["b"]), int(sw["frame"])
        if a_ == b_ or not (0 <= a_ < n and 0 <= b_ < n):
            continue
        for k in out:
            tmp = out[k][a_, f:].copy()
            out[k][a_, f:] = out[k][b_, f:]
            out[k][b_, f:] = tmp
    return out


def finish(outdir, clean=True):
    z = np.load(os.path.join(outdir, "tracks.npz"))
    fps, ncam = float(z["fps"]), int(z["cameras"])
    tracks = {k: z[k] for k in ("skeleton", "error", "ncams")}
    edits = load_edits(outdir)
    badge_info = None
    try:
        import props
        tracks, badge_info = props.order_by_badges(outdir, tracks, fps)
        if badge_info:
            print("[4] метки на груди: " + ", ".join(f"актёр {b['actor'] + 1} = метка {b['id']} (видна {b['seen_pct']}%)"
                                                     for b in badge_info), flush=True)
    except Exception as e:
        print(f"[4] метки на груди не прочитаны: {e}")
    tracks = apply_swaps(tracks, edits.get("swaps", []))
    trim = edits.get("trim")
    nf_full = tracks["skeleton"].shape[1]
    if trim:
        t0, t1 = max(0, int(trim[0])), min(nf_full - 1, int(trim[1]))
        if t1 > t0:
            tracks = {k: v[:, t0:t1 + 1] for k, v in tracks.items()}
            trim = [t0, t1]
            print(f"[5] обрезка: кадры {t0}–{t1} из {nf_full}", flush=True)
        else:
            trim = None
    na, nf = tracks["skeleton"].shape[:2]
    tracks["skeleton"] = tracks["skeleton"].copy()
    n_bad_legs = sum(reject_bad_legs(tracks["skeleton"][i]) for i in range(na))
    if n_bad_legs:
        print(f"[5] выброшено лодыжек с неправдоподобной голенью (стопа у края кадра): {n_bad_legs}", flush=True)
    report_bad_legs = n_bad_legs
    sync_info = {"source": []}
    sp = os.path.join(outdir, "sync.json")
    if os.path.isfile(sp):
        with open(sp, encoding="utf-8") as fh:
            sync_info = json.load(fh)
    report = {"cameras": ncam, "frames": nf, "fps": fps, "actors": [], "out": outdir, "sync": sync_info,
              "swaps": edits.get("swaps", []), "trim": trim, "frames_full": nf_full, "badges": badge_info}
    cleaned = {}
    if clean and na:
        from multi_actor_pipeline import process_multi_actor
        from per_actor_triangulation import ActorTriangulationResult
        inp = {}
        for i in range(na):
            sk, er = tracks["skeleton"][i], tracks["error"][i]
            vis = np.isfinite(sk[:, :17, 0]).any(1)
            # чистка (pipeline.py) знает только раскладку MediaPipe 553 — переводим до неё, иначе кости не те
            inp[i] = ActorTriangulationResult(i, nf, to_mp553(sk), er, vis,
                                              float(np.nanmean(er)) if np.isfinite(er).any() else np.nan,
                                              float(np.isfinite(sk[..., 0]).sum(1)[vis].mean()) if vis.any() else 0.0)
        try:
            # решатель длины костей (летний) ломает предплечья и голени — проверено compare_with_freemocap.py
            # пропуск дорисовываем не дольше 1/3 секунды (раньше было 10 кадров при любой частоте)
            cleaned = process_multi_actor(inp, fps=fps, align_floor=False, use_bone_length_solver=False,
                                          max_gap=max(2, int(round(fps / 3))))
        except Exception as e:
            print(f"[5] чистка упала ({e}), пишу сырой 3D")
            cleaned = {}

    fulls = []
    for i in range(na):
        raw553 = to_mp553(tracks["skeleton"][i])
        fulls.append(cleaned.get(i, {}).get("processed_skeleton", raw553) if cleaned else raw553)
    _dump = os.environ.get("MOCAP_DUMP")
    if _dump:
        np.save(os.path.join(_dump, "s1_cleaned.npy"), np.array([f[:, :33] for f in fulls]))
    fulls = [finalize_actor(fulls[i], to_mp553(tracks["skeleton"][i]), fps) for i in range(na)]
    if _dump:
        np.save(os.path.join(_dump, "s2_final.npy"), np.array([f[:, :33] for f in fulls]))
    pres = [presence(tracks["skeleton"][i], fps) for i in range(na)]
    report["present"] = [present_runs(p, fps) for p in pres]
    for i, p in enumerate(pres):
        if (~p).any():
            print(f"[5] актёр {i + 1} в кадре: " + ", ".join(f"{a:.1f}–{b:.1f} с" for a, b in report["present"][i]), flush=True)
    # пока человека нет — его нет и для касаний, ударов, ног (NaN); для выгрузки потом держим позу
    fulls = [np.where(p[:, None, None], f, np.nan) for f, p in zip(fulls, pres)]
    contacts_info = []
    if na >= 1:
        try:
            import contacts
            fulls, contacts_info = contacts.resolve(fulls, fps)
            n_other = sum(1 for c in contacts_info if c["type"] != "self")
            n_self = len(contacts_info) - n_other
            if contacts_info:
                print(f"[5] касания: между актёрами {n_other}, рука о своё тело {n_self}", flush=True)
        except Exception as e:
            print(f"[5] касания не посчитаны: {e}")
    report["contacts"] = [c for c in contacts_info if c["type"] != "self"]
    report["self_contacts"] = sum(1 for c in contacts_info if c["type"] == "self")
    report["bad_ankles"] = report_bad_legs
    try:
        import feet
        fulls, feet_info = feet.plant(fulls, fps)
        report["feet"] = feet_info
        print(f"[5] ноги: опора {feet_info['contact_pct']}% времени, скольжение было {feet_info['slide_before_mm']} мм "
              f"-> {feet_info['slide_after_mm']} мм, ниже пола было {feet_info['below_before_mm']} мм -> "
              f"{feet_info['below_after_mm']} мм", flush=True)
    except Exception as e:
        print(f"[5] ноги не выправлены: {e}")

    masked = fulls
    if _dump:
        np.save(os.path.join(_dump, "s3_feet.npy"), np.array([f[:, :33] for f in fulls]))
    fulls = [fill_time(f) if (~p).any() else f for f, p in zip(masked, pres)]
    for i in range(na):
        sk, er, nc = tracks["skeleton"][i], tracks["error"][i], tracks["ncams"][i]
        raw553 = to_mp553(sk)
        body_vis = np.isfinite(sk[:, :17, 0])
        save_actor(os.path.join(outdir, f"actor_{i}"), fulls[i], er, raw553)
        np.save(os.path.join(outdir, f"actor_{i}", "output_data", "presence.npy"), pres[i])
        np.save(os.path.join(outdir, f"actor_{i}", "output_data", "raw_triangulated_133.npy"), sk)
        # пропуски (актёр не виден дольше 0.3 с) и скачки таза (> 40 см за кадр — похоже на путаницу актёров)
        vis = body_vis.any(1)
        gaps, f0 = [], None
        for f in range(nf + 1):
            if f < nf and not vis[f]:
                f0 = f if f0 is None else f0
            elif f0 is not None:
                if f - f0 >= max(2, int(0.3 * fps)):
                    gaps.append([int(f0), int(f - 1)])
                f0 = None
        hips = np.nanmean(sk[:, [11, 12]], axis=1)  # только таз, без подмены плечами
        step = np.linalg.norm(np.diff(hips, axis=0), axis=1)     # NaN там, где таза нет в соседнем кадре
        jumps = [int(f + 1) for f in np.where(step > max(400.0, 6000.0 / fps))[0]]
        report["actors"].append({
            "gaps": gaps, "jumps": jumps,
            "actor": i,
            "frames_visible_pct": round(100.0 * body_vis.any(1).mean(), 1),
            "body_points_pct": round(100.0 * body_vis.mean(), 1),
            "mean_reproj_px": round(float(np.nanmean(er[:, :17])), 2) if np.isfinite(er[:, :17]).any() else None,
            "mean_cams_per_point": round(float(nc[:, :17][body_vis].mean()), 2) if body_vis.any() else 0,
        })
    # лишние папки от прошлого расчёта с большим числом актёров
    for d in glob.glob(os.path.join(outdir, "actor_*")):
        try:
            if int(os.path.basename(d).split("_")[1]) >= na:
                import shutil
                shutil.rmtree(d, ignore_errors=True)
        except ValueError:
            pass
    try:
        import props
        pinfo = props.process(outdir)
        if pinfo:
            report["props"] = pinfo
    except Exception as e:
        print(f"[6] предметы не посчитаны: {e}")
    try:
        import face
        fi = face.attach(os.path.dirname(os.path.abspath(outdir)), outdir, na)
        report["face"] = fi
        for x in fi:
            print(f"[6] лицо: актёр {x['actor'] + 1} <- {os.path.basename(x['session'])} "
                  f"(есть на {x['coverage_pct']}% кадров)", flush=True)
    except Exception as e:
        print(f"[6] лицо не подключено: {e}")
    try:
        import hits
        hl = hits.process(outdir, masked, fps) if na >= 2 else []
        report["hits"] = hl
        if hl:
            print(f"[6] удары: {len(hl)} (" + ", ".join(f"{h['time']:.1f} с {h['attacker'] + 1}→{h['victim'] + 1} "
                                                       f"{h['by']} в {h['part']}" for h in hl[:6]) + ")", flush=True)
    except Exception as e:
        print(f"[6] удары не найдены: {e}")
    with open(os.path.join(outdir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("[6] ГОТОВО " + os.path.join(outdir, "report.json"), flush=True)


if __name__ == "__main__":
    main()
