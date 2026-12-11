"""Съёмка CMU Panoptic -> запись FreeMoCap: калибровка камер в *_camera_calibration.toml (мм, поворот Родрига)."""
import json, os, sys
import cv2, numpy as np
calib_json, rec, cams = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
d = json.load(open(calib_json))
by = {c["name"]: c for c in d["cameras"] if c["type"] == "hd"}
out = []
for i, n in enumerate(cams):
    c = by[n]
    rv = cv2.Rodrigues(np.array(c["R"], float))[0].ravel()
    t = np.array(c["t"], float).ravel() * 10.0           # см -> мм
    K = np.array(c["K"], float)
    out.append(f'[cam_{i}]\nname = "hd_{n}"\nsize = [ {c["resolution"][0]}, {c["resolution"][1]},]\n'
               f'matrix = [ [ {K[0,0]}, {K[0,1]}, {K[0,2]},], [ {K[1,0]}, {K[1,1]}, {K[1,2]},], [ 0.0, 0.0, 1.0,],]\n'
               f'distortions = [ {", ".join(str(x) for x in c["distCoef"])},]\n'
               f'rotation = [ {rv[0]}, {rv[1]}, {rv[2]},]\ntranslation = [ {t[0]}, {t[1]}, {t[2]},]\n')
out.append('[metadata]\ncharuco_square_size = 58.0\nsource = "CMU Panoptic calibration (converted)"\n')
p = os.path.join(rec, os.path.basename(rec) + "_camera_calibration.toml")
open(p, "w").write("\n".join(out))
print("ok", p)
