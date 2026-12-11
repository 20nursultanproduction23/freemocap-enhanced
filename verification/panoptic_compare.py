"""Сравнение результата мода с эталонными скелетами CMU Panoptic (coco19, см, та же система координат, что у камер).
python panoptic_compare.py <папка записи> <папка hdPose3d_stage1_coco19> [первый кадр видео]"""
import glob, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

rec, gtdir = sys.argv[1], sys.argv[2]
f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
FROM = int(sys.argv[4]) if len(sys.argv) > 4 else 0      # сравнивать с этого кадра
PAIRS = [(1, 0, "нос"), (3, 11, "л.плечо"), (4, 13, "л.локоть"), (5, 15, "л.запястье"), (6, 23, "л.бедро"), (7, 25, "л.колено"),
         (8, 27, "л.лодыжка"), (9, 12, "п.плечо"), (10, 14, "п.локоть"), (11, 16, "п.запястье"), (12, 24, "п.бедро"),
         (13, 26, "п.колено"), (14, 28, "п.лодыжка"), (15, 2, "л.глаз"), (16, 7, "л.ухо"), (17, 5, "п.глаз"), (18, 8, "п.ухо")]
G = np.array([p[0] for p in PAIRS]); M = np.array([p[1] for p in PAIRS])
multi = os.path.join(rec, "multi_actor")
rep = json.load(open(os.path.join(multi, "report.json"), encoding="utf-8"))
t0 = (rep.get("trim") or [0])[0]
ours = [np.load(p) for p in sorted(glob.glob(os.path.join(multi, "actor_*", "output_data", "mediapipe_body_3d_xyz.npy")),
                                   key=lambda p: int(p.split("actor_")[1].split(os.sep)[0]))]
F = min(len(o) for o in ours)
P = []
for i in range(len(ours)):
    pp = os.path.join(multi, f"actor_{i}", "output_data", "presence.npy")
    P.append(np.load(pp) if os.path.isfile(pp) else None)
print(f"актёров у мода: {len(ours)}, кадров {F}")
errs, per_joint = [], []
ids = {i: [] for i in range(len(ours))}
false_pos = miss = gt_total = 0
empty_false = 0
for f in range(FROM, F):
    vf = f + t0 + f0
    p = os.path.join(gtdir, "body3DScene_%08d.json" % vf)
    gt = json.load(open(p))["bodies"] if os.path.isfile(p) else []
    gts = [(b["id"], np.array(b["joints19"]).reshape(19, 4)) for b in gt]
    pres = [i for i, o in enumerate(ours) if np.isfinite(o[f, M]).all(-1).sum() >= 8 and (P[i] is None or P[i][f])]
    if not gts:
        empty_false += len(pres)
        continue
    gt_total += len(gts)
    C = np.full((len(pres), len(gts)), 1e9)
    for a, i in enumerate(pres):
        for b, (_, g) in enumerate(gts):
            ok = np.isfinite(ours[i][f, M]).all(-1) & (g[G, 3] > 0.1)
            if ok.sum() >= 6:
                C[a, b] = np.mean(np.linalg.norm(ours[i][f, M][ok] - g[G, :3][ok] * 10, axis=-1))
    r, c = linear_sum_assignment(C) if len(pres) else ([], [])
    matched = set()
    for a, b in zip(r, c):
        if C[a, b] < 300:                                  # ближе 30 см в среднем — это он
            i = pres[a]; matched.add(b)
            g = gts[b][1]
            d = np.linalg.norm(ours[i][f, M] - g[G, :3] * 10, axis=-1)
            d[(g[G, 3] <= 0.1) | ~np.isfinite(d)] = np.nan
            per_joint.append(d); errs.append(np.nanmean(d))
            ids[i].append((f, gts[b][0]))
        else:
            false_pos += 1
    false_pos += len(pres) - len(r)
    miss += len(gts) - len(matched)
pj = np.array(per_joint)
print(f"эталонных людей-кадров {gt_total}: найдено {gt_total - miss} ({100 * (gt_total - miss) / max(1, gt_total):.1f}%), пропущено {miss}")
print(f"лишние люди: {false_pos} в кадрах с людьми, {empty_false} в пустой комнате")
if len(errs):
    print(f"ошибка суставов: в среднем {np.mean(errs) / 10:.1f} см, медиана {np.median(errs) / 10:.1f} см, 95% кадров < {np.percentile(errs, 95) / 10:.1f} см")
    for k, (_, _, n) in enumerate(PAIRS):
        print(f"   {n:12s} {np.nanmedian(pj[:, k]) / 10:5.1f} см")
for i, lst in ids.items():
    if not lst:
        print(f"актёр {i + 1}: ни разу не совпал с эталоном"); continue
    g = [x[1] for x in lst]
    sw = sum(1 for a, b in zip(g[:-1], g[1:]) if a != b)
    vals, cnt = np.unique(g, return_counts=True)
    print(f"актёр {i + 1}: человек эталона {dict(zip(vals.tolist(), cnt.tolist()))}, смен человека {sw}")
