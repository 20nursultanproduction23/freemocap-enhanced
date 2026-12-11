"""
Проверка расстановки камер ДО съёмки по настоящей калибровке FreeMoCap: схема площадки сверху —
сколько камер видят человека целиком в каждой точке.

    python coverage_check.py <калибровка.toml | папка_записи> [--cam-height 1.5] [--out схема.png]

(Летний camera_coverage.py считает по углам, введённым руками; этот — по калибровке.)

Как считаем.
  * Из калибровки: где стоит каждая камера, куда смотрит, какой угол обзора (матрица объектива, размер кадра).
  * Пол: если в папке уже есть обработанная запись — по ступням; иначе считаем, что камеры висят
    на высоте --cam-height над полом, а «вниз» — среднее направление «вниз» кадров камер.
  * В каждой клетке пола 20×20 см ставим «человека» от лодыжек (10 см) до макушки (180 см) и считаем камеры,
    которые видят его целиком (с запасом 3% у краёв кадра) и не дальше --max-dist.
  * Для мокапа точку должны видеть хотя бы 2 камеры, хорошо — 3 и больше.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

BODY_HEIGHTS_MM = np.array([100, 500, 900, 1300, 1600, 1800], float)  # лодыжка … макушка


def load_cameras(toml_path):
    import cv2
    try:
        import tomllib
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
    except ImportError:
        import toml
        data = toml.load(toml_path)
    cams = []
    for key in sorted((k for k in data if k.startswith("cam_")), key=lambda k: int(k[4:])):
        c = data[key]
        R = cv2.Rodrigues(np.array(c["rotation"], float))[0]
        t = np.array(c["translation"], float)
        cams.append(dict(name=c.get("name", key), K=np.array(c["matrix"], float), R=R, t=t,
                         w=int(c["size"][0]), h=int(c["size"][1]), center=-R.T @ t,
                         fwd=R.T @ np.array([0, 0, 1.0]), down=R.T @ np.array([0, 1.0, 0]),
                         right=R.T @ np.array([1.0, 0, 0])))
    return cams


def find_toml(path):
    if path.lower().endswith(".toml"):
        return path, None
    # только файлы калибровки (в папке настроек FreeMoCap лежит и most_recent_recording.toml — это не она)
    t = glob.glob(os.path.join(path, "*calibration*.toml"))
    if not t:
        last = os.path.expanduser("~/freemocap_data/logs_info_and_settings/last_successful_calibration.toml")
        t = [last] if os.path.exists(last) else []
    if not t:   # самая свежая калибровка из записей
        t = sorted(glob.glob(os.path.expanduser("~/freemocap_data/recording_sessions/**/*camera_calibration*.toml"),
                             recursive=True), key=os.path.getmtime, reverse=True)[:1]
    if not t:
        raise FileNotFoundError("калибровки камер пока нет — сначала откалибруйте камеры в FreeMoCap "
                                "или выберите папку записи с калибровкой")
    return t[0], path if glob.glob(os.path.join(path, "*calibration*.toml")) else None


def floor_from_recording(rec, up):
    """Высота пола (вдоль up) по ступням уже обработанной записи, если она есть."""
    if not rec:
        return None
    # только наш результат: он в системе калибровки (FreeMoCap свой output_data поворачивает)
    cand = glob.glob(os.path.join(rec, "multi_actor", "actor_*", "output_data", "mediapipe_body_3d_xyz.npy"))
    hs = []
    for p in cand:
        b = np.load(p)[:, 27:33].reshape(-1, 3)
        b = b[np.isfinite(b).all(1)]
        if len(b):
            hs.append(b @ up)
    if not hs:
        return None
    return float(np.percentile(np.concatenate(hs), 2)) - 30.0


def visible(cam, pts, max_dist, margin=0.03):
    """pts (N,3) мм -> bool (N,): точка перед камерой, в кадре и не дальше max_dist."""
    pc = pts @ cam["R"].T + cam["t"]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam["K"][0, 0] * pc[:, 0] / z + cam["K"][0, 2]
        v = cam["K"][1, 1] * pc[:, 1] / z + cam["K"][1, 2]
    mu, mv = cam["w"] * margin, cam["h"] * margin
    dist = np.linalg.norm(pts - cam["center"], axis=1)
    return (z > 300) & (u > mu) & (u < cam["w"] - mu) & (v > mv) & (v < cam["h"] - mv) & (dist < max_dist)


def up_from_body(rec):
    """Верх по телу: от ступней к голове, усреднено по всем кадрам и актёрам."""
    if not rec:
        return None
    v = []
    for p in glob.glob(os.path.join(rec, "multi_actor", "actor_*", "output_data", "mediapipe_body_3d_xyz.npy")):
        b = np.load(p)
        d = np.nanmean(b[:, [0, 11, 12]], 1) - np.nanmean(b[:, [27, 28]], 1)
        d = d[np.isfinite(d).all(1)]
        if len(d):
            v.append(np.median(d / np.linalg.norm(d, axis=1, keepdims=True), 0))
    if not v:
        return None
    u = np.mean(v, 0)
    return u / np.linalg.norm(u)


def up_from_cameras(cams):
    """Камеры почти не заваливают набок: их ось «вправо» лежит в плоскости пола. Верх — перпендикуляр ко всем
    осям «вправо» (наименьшее сингулярное направление). Наклон камер вниз на это не влияет."""
    rough = -np.mean([c["down"] for c in cams], axis=0)
    rough /= np.linalg.norm(rough)
    if len(cams) < 2:
        return rough
    _, sv, vt = np.linalg.svd(np.array([c["right"] for c in cams]))
    if sv[-1] > 0.5 * sv[-2]:  # камеры смотрят почти в одну сторону — плоскость не определить
        return rough
    up = vt[-1]
    return up if up @ rough > 0 else -up


def coverage(cams, cam_height_mm=1500.0, rec=None, cell_mm=200.0, max_dist_mm=8000.0):
    up = up_from_body(rec)
    if up is None:
        up = up_from_cameras(cams)
    centers = np.array([c["center"] for c in cams])
    floor = floor_from_recording(rec, up)
    by_feet = floor is not None
    if floor is None:
        floor = float(np.mean(centers @ up)) - cam_height_mm
    fwd0 = cams[0]["fwd"] - (cams[0]["fwd"] @ up) * up
    e1 = fwd0 / np.linalg.norm(fwd0)
    e2 = np.cross(up, e1)
    flat = lambda p: np.stack([p @ e1, p @ e2], -1)
    c2 = flat(centers)
    look = np.array([flat(c["center"] + c["fwd"] * 4500) for c in cams])  # куда смотрят камеры
    pts2 = np.vstack([c2, look])
    lo, hi = pts2.min(0) - 2000, pts2.max(0) + 2000
    xs = np.arange(lo[0], hi[0], cell_mm) + cell_mm / 2
    ys = np.arange(lo[1], hi[1], cell_mm) + cell_mm / 2
    gx, gy = np.meshgrid(xs, ys)
    base = (gx[..., None] * e1 + gy[..., None] * e2 + floor * up).reshape(-1, 3)
    n_full = np.zeros(gx.shape, int)
    for cam in cams:
        vis = np.stack([visible(cam, base + h * up, max_dist_mm) for h in BODY_HEIGHTS_MM], 1)
        n_full += vis.all(1).reshape(gx.shape)
    cell_m2 = (cell_mm / 1000) ** 2
    # самый большой квадрат, где везде 3+ камеры — «рабочая площадка»
    ok = n_full >= 3
    dp = np.zeros(ok.shape, int)
    best, side = None, 0
    for i in range(ok.shape[0]):
        for j in range(ok.shape[1]):
            if ok[i, j]:
                dp[i, j] = 1 + (min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]) if i and j else 0)
                if dp[i, j] > side:
                    side, best = dp[i, j], (i, j)
    stats = {
        "cameras": len(cams),
        "floor_by_feet": by_feet,
        "area_3plus_m2": round(float(ok.sum() * cell_m2), 1),
        "area_2plus_m2": round(float((n_full >= 2).sum() * cell_m2), 1),
        "square_3plus_m": round(side * cell_mm / 1000, 1),
        "cam_heights_m": [round(float((c["center"] @ up - floor) / 1000), 2) for c in cams],
        "per_camera_m2": [],
    }
    for cam in cams:
        vis = np.stack([visible(cam, base + h * up, max_dist_mm) for h in BODY_HEIGHTS_MM], 1).all(1)
        stats["per_camera_m2"].append(round(float(vis.sum() * cell_m2), 1))
    track = None  # где ходили актёры уже обработанной записи — для сверки
    if rec:
        tr = []
        for p in glob.glob(os.path.join(rec, "multi_actor", "actor_*", "output_data", "mediapipe_body_3d_xyz.npy")):
            hip = np.nanmean(np.load(p)[:, [23, 24]], axis=1)
            tr.append(flat(hip[np.isfinite(hip).all(1)]))
        track = tr or None
    geo = dict(xs=xs, ys=ys, n_full=n_full, cams2=c2, best=best, side=side, cell=cell_mm, track=track,
               fwd2=np.array([flat(c["fwd"]) for c in cams]))
    return stats, geo


T = {
    "ru": {
        "good": "Хорошо: есть площадка {s}×{s} м, где каждого актёра видят 3 камеры и больше.",
        "tight": "Тесновато: площадка, где видят 3+ камеры, всего {s}×{s} м. Для двоих актёров лучше 2.5×2.5 м и "
                 "больше — отодвиньте камеры дальше или разверните их к середине.",
        "bad": "Плохо: места, где актёра видят 3+ камеры, почти нет ({a} м²). Направьте все камеры в одну общую точку "
               "посередине площадки.",
        "low": "Камеры {c} стоят ниже 80 см — их легко закрыть телом. Поднимите на 1.5–2 м.",
        "few": "Камер меньше трёх — для нескольких актёров мало.",
        "lazy": "Камера {c} почти никого не видит целиком ({a} м²) — разверните её к площадке.",
        "floor_feet": "Пол найден по ступням записи.",
        "floor_guess": "Пол посчитан из того, что камеры висят на высоте {h} м (обработанной записи ещё нет).",
        "title": "Сколько камер видят человека целиком (вид сверху)",
        "legend": ["не видно", "1 камера", "2 камеры", "3 камеры", "4 и больше"],
        "square": "площадка\n{s}×{s} м", "m": "метры",
    },
    "en": {
        "good": "Good: there is a {s}×{s} m area where every actor is seen by 3 or more cameras.",
        "tight": "Tight: the 3+ camera area is only {s}×{s} m. For two actors aim for 2.5×2.5 m or more — move "
                 "cameras back or turn them to the centre.",
        "bad": "Bad: almost no area is seen by 3+ cameras ({a} m²). Point all cameras at one common spot in the middle.",
        "low": "Cameras {c} are below 80 cm — bodies will block them easily. Raise them to 1.5–2 m.",
        "few": "Fewer than three cameras — not enough for several actors.",
        "lazy": "Camera {c} barely sees a whole person anywhere ({a} m²) — turn it towards the stage.",
        "floor_feet": "Floor found from the feet in the recording.",
        "floor_guess": "Floor estimated assuming cameras are {h} m high (no processed recording yet).",
        "title": "How many cameras see a whole person (top view)",
        "legend": ["not seen", "1 camera", "2 cameras", "3 cameras", "4 or more"],
        "square": "stage\n{s}×{s} m", "m": "metres",
    },
}


def advice(stats, cam_height=1.5, lang="ru"):
    t = T[lang]
    out = []
    s, a = stats["square_3plus_m"], stats["area_3plus_m2"]
    out.append(t["good" if s >= 2.5 else "tight" if s >= 1.5 else "bad"].format(s=s, a=a))
    if stats["cameras"] < 3:
        out.append(t["few"])
    lazy = [i + 1 for i, m in enumerate(stats["per_camera_m2"]) if m < 1.0]
    if lazy:
        out.append(t["lazy"].format(c=", ".join(map(str, lazy)), a=min(stats["per_camera_m2"])))
    if stats["floor_by_feet"]:
        low = [i + 1 for i, h in enumerate(stats["cam_heights_m"]) if h < 0.8]
        if low:
            out.append(t["low"].format(c=", ".join(map(str, low))))
        out.append(t["floor_feet"])
    else:
        out.append(t["floor_guess"].format(h=cam_height))
    return out


def draw(geo, out_png, lang="ru"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    from matplotlib.colors import ListedColormap, BoundaryNorm
    t = T[lang]
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    xs, ys = geo["xs"] / 1000, geo["ys"] / 1000
    cmap = ListedColormap(["#f2f2f4", "#f6c7c3", "#f7d9a0", "#bfe3b4", "#6cc070"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 99], cmap.N)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    ax.pcolormesh(xs, ys, geo["n_full"], cmap=cmap, norm=norm, shading="nearest")
    for i, (c, f) in enumerate(zip(geo["cams2"] / 1000, geo["fwd2"])):
        f = f / (np.linalg.norm(f) + 1e-9)
        ax.annotate("", xy=c + f * 0.9, xytext=c, arrowprops=dict(arrowstyle="-|>", color="#1d1d1f", lw=1.6))
        ax.plot(*c, "s", color="#1a73e8", ms=11)
        ax.text(c[0] - f[0] * 0.35, c[1] - f[1] * 0.35, str(i + 1), ha="center", va="center", fontsize=12,
                weight="bold", color="#1a73e8")
    for k, tr in enumerate(geo.get("track") or []):
        ax.plot(tr[:, 0] / 1000, tr[:, 1] / 1000, ".", ms=3, color=["#6a1b9a", "#e65100", "#00838f", "#ad1457"][k % 4],
                alpha=0.7, label=None)
    if geo["best"] is not None:
        i, j = geo["best"]
        s = geo["side"] * geo["cell"] / 1000
        x1, y1 = xs[j] + geo["cell"] / 2000, ys[i] + geo["cell"] / 2000
        ax.add_patch(plt.Rectangle((x1 - s, y1 - s), s, s, fill=False, ec="#1b5e20", lw=2.2, ls="--"))
        ax.text(x1 - s / 2, y1 - s / 2, t["square"].format(s=f"{s:.1f}"), ha="center", va="center", fontsize=10,
                color="#1b5e20", weight="bold")
    ax.set_aspect("equal")
    ax.set_xlabel(t["m"])
    ax.set_ylabel(t["m"])
    ax.grid(True, color="#ffffff", lw=0.6)
    ax.legend(handles=[mp.Patch(color=cmap(k), label=l) for k, l in enumerate(t["legend"])],
              loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_title(t["title"], fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def run(path, cam_height=1.5, max_dist=8.0, out=None, lang="ru"):
    toml_path, rec = find_toml(path)
    cams = load_cameras(toml_path)
    if len(cams) == 0:
        raise ValueError(f"в файле калибровки нет камер: {os.path.basename(toml_path)}")
    stats, geo = coverage(cams, cam_height * 1000, rec, max_dist_mm=max_dist * 1000)
    out = out or os.path.join(rec or os.path.dirname(toml_path), "camera_coverage.png")
    draw(geo, out, lang)
    stats["advice"] = advice(stats, cam_height, lang)
    stats["image"] = out
    stats["calibration"] = toml_path
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--cam-height", type=float, default=1.5)
    ap.add_argument("--max-dist", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default="ru")
    a = ap.parse_args()
    st = run(a.path, a.cam_height, a.max_dist, a.out, a.lang)
    for line in st["advice"]:
        print(line)
    print(f"высота камер {st['cam_heights_m']} м, каждая видит {st['per_camera_m2']} м²")
    print(f"ГОТОВО {st['image']}")


if __name__ == "__main__":
    main()
