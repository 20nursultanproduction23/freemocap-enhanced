"""
Отдельный процесс распознавания для живого скелета (в окне FreeMoCap уже загружен Qt, и onnxruntime в том же
процессе не запускается — поэтому распознавание живёт тут). Вход (stdin): [uint32 длина][json-заголовок]
[uint32 длина][jpeg]. Выход (stdout): строка JSON на каждый кадр.
"""
import json
import os
import struct
import sys

import numpy as np


def read_exact(f, n):
    b = b""
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            return None
        b += c
    return b


def main():
    # всё, что печатают библиотеки, — в stderr; stdout только для ответов
    real = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import onnxruntime  # noqa: F401  — до cv2/прочего
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mocap_multi
    dev = sys.argv[1] if len(sys.argv) > 1 else "dml"
    try:
        model = mocap_multi.make_wholebody(dev, "balanced")
    except Exception:
        model = mocap_multi.make_wholebody("cpu", "balanced")
    out = real
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    inp = sys.stdin.buffer
    while True:
        h = read_exact(inp, 4)
        if h is None:
            break
        head = json.loads(read_exact(inp, struct.unpack("<I", h)[0]))
        n = struct.unpack("<I", read_exact(inp, 4))[0]
        img = cv2.imdecode(np.frombuffer(read_exact(inp, n), np.uint8), cv2.IMREAD_COLOR)
        kp, sc = model(img)
        kp, sc = np.asarray(kp), np.asarray(sc)
        H, W = img.shape[:2]
        pts, scs = [], []
        if kp.ndim == 3 and len(kp):
            for p, s in zip(kp[:, :17, :2] / [W, H], sc[:, :17]):
                if s.mean() > 0.35:
                    pts.append(np.round(p, 4).tolist())
                    scs.append(np.round(s, 3).tolist())
        out.write(json.dumps({"cam": head["cam"], "pts": pts, "scs": scs}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
