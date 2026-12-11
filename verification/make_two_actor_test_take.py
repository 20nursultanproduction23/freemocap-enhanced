"""
Проверка цепочки mocap_multi.py на двух актёрах без нейросети — с известным правильным ответом.

Берём настоящую запись FreeMoCap (3 камеры, один человек) и её 3D-скелет. Второй «актёр» — тот же человек,
который ходит по кругу вокруг первого (на 1.2–1.6 м), проходя между ним и камерами. Обоих проецируем в каждую
камеру настоящей калибровкой (с искажением объектива), добавляем шум 2 пикс., точки за кадром и заслонённые
другим человеком помечаем невидимыми. Дальше — обычная обработка mocap_multi.py (поиск людей берётся из
подготовленного кэша) и сравнение с правдой: точность в мм и путаница актёров.

    python verification/make_two_actor_test_take.py [папка_тестовых_данных]
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from calibration_loader import load_calibration_toml  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("FREEMOCAP_TEST_DATA", ""), "freemocap_test_data")
OUT = os.path.join(os.path.dirname(SRC), "two_actors_geometry_test")

# MediaPipe (тело 33, правая рука 21, левая рука 21) -> COCO-WholeBody 133
COCO_FROM_MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26,
                15: 27, 16: 28, 17: 31, 18: 31, 19: 29, 20: 32, 21: 32, 22: 30}
for k in range(21):
    COCO_FROM_MP[91 + k] = 33 + 21 + k   # левая рука
    COCO_FROM_MP[112 + k] = 33 + k       # правая рука


def to_coco(mp553):
    f = mp553.shape[0]
    out = np.full((f, 133, 3), np.nan)
    for c, m in COCO_FROM_MP.items():
        out[:, c] = mp553[:, m]
    return out


def main():
    rng = np.random.default_rng(7)
    calib_path = [os.path.join(SRC, f) for f in os.listdir(SRC) if f.endswith("camera_calibration.toml")][0]
    calib = load_calibration_toml(calib_path)
    import tomllib
    raw = tomllib.load(open(calib_path, "rb"))
    cams = [raw[k] for k in sorted(raw) if k.startswith("cam_")]
    sk = np.load(os.path.join(SRC, "output_data", "raw_data", "mediapipe3dData_numFrames_numTrackedPoints_spatialXYZ.npy"))
    A = to_coco(sk)
    nf = A.shape[0]

    # «пол»: ось, вдоль которой человек вытянут (голова-ступни), — вверх; второй ходит в перпендикулярной плоскости
    up = np.nanmean(A[:, 0] - (A[:, 15] + A[:, 16]) / 2, axis=0)
    up /= np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    B = np.empty_like(A)
    for f in range(nf):
        th = 2 * np.pi * f / nf * 1.25
        r = 1400 + 200 * np.sin(3 * th)
        B[f] = A[f] + r * (np.cos(th) * e1 + np.sin(th) * e2)
    truth = {0: A, 1: B}

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "synchronized_videos"))
    vids = sorted(os.listdir(os.path.join(SRC, "synchronized_videos")))
    for v in vids:
        open(os.path.join(OUT, "synchronized_videos", v), "wb").close()  # пустышки: имена для кэша
    shutil.copy(calib_path, OUT)

    dets = np.empty((len(cams), nf), dtype=object)
    hidden = 0
    for ci, cam in enumerate(cams):
        K = np.array(cam["matrix"], float)
        D = np.array(cam["distortions"], float)
        rv, tv = np.array(cam["rotation"], float), np.array(cam["translation"], float)
        R, _ = cv2.Rodrigues(rv)
        w, h = cam["size"]
        for f in range(nf):
            people = []
            for pid in (0, 1):
                X = truth[pid][f]
                ok = np.isfinite(X[:, 0])
                uv = np.full((133, 2), np.nan)
                if ok.any():
                    p, _ = cv2.projectPoints(X[ok].reshape(-1, 1, 3), rv, tv, K, D)
                    uv[ok] = p.reshape(-1, 2) + rng.normal(0, 2.0, (ok.sum(), 2))
                depth = (X @ R.T + tv)[:, 2]
                vis = ok & (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                people.append((uv, vis, depth))
            # заслонение: точка закрыта, если в её пикселе (±25) есть более близкий другой человек
            frame_b, frame_k = [], []
            for pid, (uv, vis, depth) in enumerate(people):
                ouv, ovis, odep = people[1 - pid]
                occ = np.zeros(133, bool)
                for j in np.where(vis)[0]:
                    d = np.linalg.norm(ouv[ovis] - uv[j], axis=1)
                    if np.any((d < 25) & (odep[ovis] < depth[j])):
                        occ[j] = True
                v = vis & ~occ
                hidden += int(occ.sum())
                if v[:17].sum() < 5:
                    continue
                k = np.zeros((133, 3))
                k[:, :2] = np.where(v[:, None], uv, 0)
                k[:, 2] = np.where(v, 0.9, 0.0)
                bx = uv[v]
                frame_b.append([bx[:, 0].min(), bx[:, 1].min(), bx[:, 0].max(), bx[:, 1].max()])
                frame_k.append(k)
            order = rng.permutation(len(frame_k))  # порядок людей в кадре случаен, как у нейросети
            dets[ci, f] = (np.array(frame_b)[order].reshape(-1, 4), np.array(frame_k)[order].reshape(-1, 133, 3))
    os.makedirs(os.path.join(OUT, "multi_actor"))
    np.savez(os.path.join(OUT, "multi_actor", "detections.npz"), dets=dets, videos=np.array(vids), fps=30.0, max_frames=-1)
    print(f"подготовлено: {len(cams)} камеры, {nf} кадров, заслонённых точек {hidden}")

    r = subprocess.run([sys.executable, os.path.join(HERE, "mocap_multi.py"), OUT, "--actors", "2", "--no-clean"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    tail = "\n".join(l for l in r.stdout.splitlines() if l.startswith("[")) + r.stderr[-2000:]
    print(tail)
    if r.returncode != 0:
        sys.exit("обработка упала")

    # сравнение с правдой (сырое 3D, до чистки): каждому кадру — к какому настоящему актёру ближе
    body = list(range(17))
    total_err, n, swaps = [], 0, 0
    for i in (0, 1):
        got = np.load(os.path.join(OUT, "multi_actor", f"actor_{i}", "output_data", "raw_triangulated_133.npy"))
        owner = []
        for f in range(nf):
            g = got[f, body]
            if not np.isfinite(g).any():
                owner.append(-1)
                continue
            d = [np.nanmean(np.linalg.norm(g - truth[p][f, body], axis=1)) for p in (0, 1)]
            owner.append(int(np.argmin(d)))
            total_err.append(min(d))
        owner = np.array(owner)
        main_owner = np.bincount(owner[owner >= 0]).argmax()
        wrong = int(((owner >= 0) & (owner != main_owner)).sum())
        swaps += wrong
        print(f"актёр {i}: это настоящий {main_owner}, кадров с чужим скелетом {wrong} из {(owner >= 0).sum()}, "
              f"виден {100 * (owner >= 0).mean():.0f}% кадров")
    print(f"средняя ошибка суставов тела: {np.median(total_err):.1f} мм (медиана), {np.mean(total_err):.1f} мм (среднее)")
    print(f"ПУТАНИЦА АКТЁРОВ: {swaps} кадров")


if __name__ == "__main__":
    main()
