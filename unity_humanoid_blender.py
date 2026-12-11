"""
Запускается ВНУТРИ Blender (blender -b -P unity_humanoid_blender.py -- <папка_актёра> <выход.fbx> <fps>).

Из точек актёра (output_data/mediapipe_*_3d_xyz.npy, мм) строит скелет с костями как у Mixamo
(Hips, Spine, Spine1, Spine2, Neck, Head, LeftShoulder, LeftArm, LeftForeArm, LeftHand, пальцы,
LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase …) в T-позе по настоящим длинам костей актёра, считает поворот
каждой кости в каждом кадре и сохраняет FBX — Unity принимает его как Humanoid, анимация сразу
надевается на любого гуманоида.

Повороты: для каждой кости задаём «направление» (от сустава к следующему) и «подсказку поворота вокруг
себя» (например, ширина ладони для предплечья и кисти, носок стопы для ноги). Из пары строим тройку осей,
в T-позе — та же пара известна, разница и есть поворот кости.
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
ACTOR, OUT_FBX, FPS = argv[0], argv[1], float(argv[2])
NAME = os.path.basename(os.path.normpath(ACTOR))

od = os.path.join(ACTOR, "output_data")
body = np.load(os.path.join(od, "mediapipe_body_3d_xyz.npy")) / 1000.0
lh = np.load(os.path.join(od, "mediapipe_left_hand_3d_xyz.npy")) / 1000.0
rh = np.load(os.path.join(od, "mediapipe_right_hand_3d_xyz.npy")) / 1000.0
F = body.shape[0]
_raw = os.path.join(od, "raw_triangulated_133.npy")
lips = np.load(_raw)[:F, [23 + 62, 23 + 66]] / 1000.0 if os.path.exists(_raw) else np.full((F, 2, 3), np.nan)


def nrm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1, n)


# ------------------------------------------------------------------ в оси Blender: Z вверх, лицом к -Y, пол z=0
LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN, LHE, RHE, LFT, RFT, LEAR, REAR = \
    11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 7, 8
# общая сцена для всех актёров (scene_frame.py): взаимное положение двоих сохраняется
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_frame  # noqa: E402

W = scene_frame.load(os.path.dirname(os.path.normpath(ACTOR)), FPS)
body, lh, rh = (scene_frame.apply(W, x * 1000.0) for x in (body, lh, rh))
hipc = (body[:, LHIP] + body[:, RHIP]) / 2
shc = (body[:, LSH] + body[:, RSH]) / 2
mouth = np.linalg.norm(lips[:, 0] - lips[:, 1], axis=-1)  # открытие рта, м (поворот осей длину не меняет)


# ------------------------------------------------------------------ точки суставов по кадрам
def mix(a, b, t):
    return a + (b - a) * t


earc = (body[:, LEAR] + body[:, REAR]) / 2
neck_top = mix(shc, earc, 0.45)

# Позвоночник дугой. Точек позвонков у нас нет, но есть наклон шеи относительно туловища: когда человек
# сутулится или прогибается, шея уходит вперёд/назад сильнее обычного. Отклонение шеи от её ОБЫЧНОГО положения
# у этого актёра (медиана по дублю) задаёт, куда загибается верх спины; низ дуги выходит из таза по линии корпуса.
def torso_basis(up_v, right_v):
    u = nrm(up_v)
    r = nrm(right_v - np.sum(right_v * u, -1, keepdims=True) * u)
    return r, u, np.cross(u, r)


t0 = nrm(shc - hipc)
rr, uu, ff = torso_basis(shc - hipc, body[:, RSH] - body[:, LSH] + body[:, RHIP] - body[:, LHIP])
nd = nrm(earc - shc)
loc_nd = np.stack([np.sum(nd * rr, -1), np.sum(nd * uu, -1), np.sum(nd * ff, -1)], -1)  # шея в осях туловища
dev = loc_nd - np.nanmedian(loc_nd, 0)
dev[:, 1] = 0
bend = np.clip(dev, -0.6, 0.6) * 0.6                                                  # верх спины берёт ~60% наклона шеи
t1 = nrm(uu + bend[:, :1] * rr + bend[:, 2:3] * ff)
L = np.linalg.norm(shc - hipc, axis=-1, keepdims=True)
B1, B2 = hipc + t0 * L / 3, shc - t1 * L / 3


def bez(s_):
    return (1 - s_) ** 3 * hipc + 3 * (1 - s_) ** 2 * s_ * B1 + 3 * (1 - s_) * s_ ** 2 * B2 + s_ ** 3 * shc


P = {
    "hips": hipc, "spine": bez(0.25), "spine1": bez(0.5), "spine2": bez(0.75),
    "neck": shc, "head": neck_top, "head_top": earc + (earc - neck_top) * 0.9,
}
for side, hand, sh, el, wr, hp, kn, an, he, ft in (("Left", lh, LSH, LEL, LWR, LHIP, LKN, LAN, LHE, LFT),
                                                   ("Right", rh, RSH, REL, RWR, RHIP, RKN, RAN, RHE, RFT)):
    P[side + "Shoulder"] = mix(shc, body[:, sh], 0.15)
    P[side + "Arm"], P[side + "ForeArm"] = body[:, sh], body[:, el]
    wrist = body[:, wr]
    P[side + "Hand"] = wrist
    hv = np.isfinite(hand).all(-1)               # кисть найдена
    hand = np.where(hv[..., None], hand - hand[:, :1] + wrist[:, None], np.nan)  # кисть прикрепляем к запястью
    P[side + "_hand"] = hand
    # конец кисти — основание среднего пальца; кисть не нашлась — продолжаем предплечье
    P[side + "_hand_end"] = np.where(np.isfinite(hand[:, 9]), hand[:, 9], wrist + (wrist - body[:, el]) * 0.35)
    P[side + "UpLeg"], P[side + "Leg"], P[side + "Foot"] = body[:, hp], body[:, kn], body[:, an]
    heel, toe = body[:, he], body[:, ft]
    # подушечка стопы: трекер её не видит. Ставим на 72% от пятки к носку; если носок на полу, а пятка поднята
    # (на цыпочках) — подушечка тоже на полу, и пальцы ноги сгибаются.
    ball = mix(heel, toe, 0.72)
    on_floor = toe[:, 2] < 0.06
    ball[:, 2] = np.where(on_floor, np.minimum(ball[:, 2], toe[:, 2] + 0.012), ball[:, 2])
    P[side + "_ball"], P[side + "_toe"], P[side + "_heel"] = ball, toe, heel
    P[side + "ToeBase"] = toe

FINGERS = [("Thumb", [1, 2, 3, 4]), ("Index", [5, 6, 7, 8]), ("Middle", [9, 10, 11, 12]),
           ("Ring", [13, 14, 15, 16]), ("Pinky", [17, 18, 19, 20])]

# кость: (имя, родитель, точка начала, точка конца, подсказка поворота (функция кадров) , подсказка в T-позе)
pel_right = lambda: nrm(body[:, RHIP] - body[:, LHIP])
sh_right = lambda: nrm(body[:, RSH] - body[:, LSH])
ear_right = lambda: nrm(body[:, REAR] - body[:, LEAR])
torso_up = lambda: nrm(shc - hipc)
BONES = []


def add(name, parent, a, b, hint, rest_hint):
    BONES.append((name, parent, a, b, hint, np.array(rest_hint, float)))


add("Hips", None, "hips", "spine", pel_right, [-1, 0, 0])
add("Spine", "Hips", "spine", "spine1", lambda: nrm(mix(pel_right(), sh_right(), 0.33)), [-1, 0, 0])
add("Spine1", "Spine", "spine1", "spine2", lambda: nrm(mix(pel_right(), sh_right(), 0.66)), [-1, 0, 0])
add("Spine2", "Spine1", "spine2", "neck", sh_right, [-1, 0, 0])
add("Neck", "Spine2", "neck", "head", lambda: nrm(mix(sh_right(), ear_right(), 0.5)), [-1, 0, 0])
add("Head", "Neck", "head", "head_top", ear_right, [-1, 0, 0])
for side, sx in (("Left", 1), ("Right", -1)):
    hand = P[side + "_hand"]
    width = lambda hand=hand: nrm(hand[:, 5] - hand[:, 17])          # ширина ладони (к указательному)

    def arm_plane(side=side, sx=sx):
        n = np.cross(P[side + "ForeArm"] - P[side + "Arm"], P[side + "Hand"] - P[side + "ForeArm"])
        return nrm(n) * -sx                       # локоть, согнутый вперёд из T-позы, даёт +Z с обеих сторон

    add(side + "Shoulder", "Spine2", side + "Shoulder", side + "Arm", torso_up, [0, 0, 1])
    add(side + "Arm", side + "Shoulder", side + "Arm", side + "ForeArm", arm_plane, [0, 0, 1])
    add(side + "ForeArm", side + "Arm", side + "ForeArm", side + "Hand", (width, arm_plane), ([0, -1, 0], [0, 0, 1]))
    P[side + "Hand_tip"] = P[side + "_hand_end"]
    add(side + "Hand", side + "ForeArm", side + "Hand", side + "Hand_tip", (width, arm_plane), ([0, -1, 0], [0, 0, 1]))
    for fname, idx in FINGERS:
        for k in range(3):
            key_a, key_b = f"{side}_f_{fname}{k}", f"{side}_f_{fname}{k + 1}"
            P[key_a], P[key_b] = hand[:, idx[k]], hand[:, idx[k + 1]]
            parent = side + "Hand" if k == 0 else f"{side}Hand{fname}{k}"
            add(f"{side}Hand{fname}{k + 1}", parent, key_a, key_b, width, [0, -1, 0])
    foot_fwd = lambda side=side: nrm(P[side + "_toe"] - P[side + "_heel"])
    foot_right = lambda side=side: nrm(np.cross(P[side + "_toe"] - P[side + "_heel"], P[side + "Leg"] - P[side + "Foot"]))
    add(side + "UpLeg", "Hips", side + "UpLeg", side + "Leg", foot_fwd, [0, -1, 0])
    add(side + "Leg", side + "UpLeg", side + "Leg", side + "Foot", foot_fwd, [0, -1, 0])
    add(side + "Foot", side + "Leg", side + "Foot", side + "_ball", (foot_right, pel_right), ([-1, 0, 0], [-1, 0, 0]))
    add(side + "ToeBase", side + "Foot", side + "_ball", side + "_toe", (foot_right, pel_right), ([-1, 0, 0], [-1, 0, 0]))

# ------------------------------------------------------------------ длины костей и T-поза
def med_len(a, b):
    d = np.linalg.norm(P[b] - P[a], axis=-1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else 0.0


DEFAULT = {"Thumb": [0.035, 0.03, 0.025], "Index": [0.04, 0.025, 0.02], "Middle": [0.045, 0.028, 0.022],
           "Ring": [0.042, 0.026, 0.02], "Pinky": [0.032, 0.02, 0.018]}
rest_dir = {}
for name, parent, a, b, hint, rh_ in BONES:
    if name.startswith(("Left", "Right")):
        sx = 1 if name.startswith("Left") else -1
        if "Shoulder" in name or "Arm" in name or "Hand" in name:
            d = [sx, 0, 0]
            if "Thumb" in name:
                d = [sx * 0.7, -0.7, 0]
        elif "UpLeg" in name or name.endswith("Leg"):
            d = [0, 0, -1]
        elif "Foot" in name or "ToeBase" in name:
            d = [0, -1, 0]
        else:
            d = [0, 0, 1]
    else:
        d = [0, 0, 1]
    rest_dir[name] = nrm(np.array(d, float))

lengths = {}
for name, parent, a, b, hint, rh_ in BONES:
    L = med_len(a, b)
    if "Hand" in name and any(f in name for f in DEFAULT) and (not np.isfinite(L) or L < 0.005):
        f = next(f for f in DEFAULT if f in name)
        L = DEFAULT[f][int(name[-1]) - 1]
    if name.endswith("Hand") and (not np.isfinite(L) or L < 0.03):
        L = 0.08
    lengths[name] = max(L, 0.01)

# ------------------------------------------------------------------ скелет в Blender
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(round(FPS))
scene.frame_start, scene.frame_end = 0, F - 1
arm_data = bpy.data.armatures.new(NAME + "_rig")
arm = bpy.data.objects.new(NAME, arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
heads = {}
hip_h = float(np.nanmedian(hipc[:, 2]))
for name, parent, a, b, hint, rh_ in BONES:
    eb = arm_data.edit_bones.new(name)
    if parent is None:
        head = np.array([0, 0, hip_h])
    elif "Shoulder" in name or name.endswith("UpLeg"):
        # от родителя, но сбоку: плечо — на высоте Spine2+, бедро — сбоку от таза
        sx = 1 if name.startswith("Left") else -1
        if "Shoulder" in name:
            head = heads["Spine2"] + rest_dir["Spine2"] * lengths["Spine2"] + np.array([sx * 0.02, 0, -0.02])
        else:
            half = med_len("LeftUpLeg", "RightUpLeg") / 2 or 0.09
            head = np.array([sx * half, 0, hip_h])
    elif name.endswith("Hand" + "Thumb1") or any(name.endswith(f"Hand{f}1") for f, _ in FINGERS):
        side = "Left" if name.startswith("Left") else "Right"
        sx = 1 if side == "Left" else -1
        fname = name[len(side) + 4:-1]
        across = {"Thumb": -0.02, "Index": -0.02, "Middle": 0.0, "Ring": 0.018, "Pinky": 0.034}[fname]
        along = {"Thumb": 0.02, "Index": 0.085, "Middle": 0.085, "Ring": 0.08, "Pinky": 0.072}[fname]
        hh = heads[side + "Hand"]
        head = hh + np.array([sx * along, across, 0])
    else:
        ph = heads[parent]
        head = ph + rest_dir[parent] * lengths[parent]
    heads[name] = head
    eb.head = Vector(head)
    eb.tail = Vector(head + rest_dir[name] * lengths[name])
    eb.roll = 0
    if parent:
        eb.parent = arm_data.edit_bones[parent]
        eb.use_connect = False
# челюсть — от основания черепа вперёд-вниз; поворот задаём по открытию рта
eb = arm_data.edit_bones.new("Jaw")
hb = arm_data.edit_bones["Head"]
eb.head = hb.head + Vector((0, -0.03, 0.05))
eb.tail = eb.head + Vector((0, -0.075, -0.045))
eb.roll = 0
eb.parent = hb
bpy.ops.object.mode_set(mode="OBJECT")

# ------------------------------------------------------------------ повороты по кадрам
def frame_of(y, hint):
    """тройка осей (F,3,3) столбцами: x — по подсказке, y — вдоль кости, z = x × y."""
    y = nrm(y)
    x = nrm(hint - (np.sum(hint * y, -1, keepdims=True)) * y)
    z = np.cross(x, y)
    return np.stack([x, y, z], -1)


def hold(a):
    """дыры (NaN) держим прошлым значением, в начале — первым известным."""
    a = a.copy()
    ok = np.isfinite(a).all(-1)
    if not ok.any():
        return a
    first = np.argmax(ok)
    a[:first] = a[first]
    for i in range(first + 1, len(a)):
        if not ok[i]:
            a[i] = a[i - 1]
    return a


rest_local = {pb.name: np.array(arm_data.bones[pb.name].matrix_local.to_3x3()) for pb in arm.pose.bones}
world = {}
for name, parent, a, b, hint, rest_hint in BONES:
    d = hold(P[b] - P[a])
    if not np.isfinite(d).all():                 # точка не найдена ни разу — кость как в T-позе
        d = np.broadcast_to(rest_dir[name], (F, 3)).copy()
    hints = hint if isinstance(hint, tuple) else (hint,)
    rests = list(rest_hint) if np.ndim(rest_hint) == 2 else [rest_hint]
    h = np.full((F, 3), np.nan)
    hr = np.full((F, 3), np.nan)
    dn = nrm(d)
    for fn, rv in zip(hints, rests):             # первая подходящая подсказка в каждом кадре
        cand = fn()
        cand = cand - np.sum(cand * dn, -1, keepdims=True) * dn
        good = np.isfinite(cand).all(-1) & (np.linalg.norm(cand, axis=-1) > 0.25) & ~np.isfinite(h).all(-1)
        h[good], hr[good] = cand[good], rv
    h, hr = hold(h), hold(hr)
    if not np.isfinite(h).all():                 # подсказки нет ни в одном кадре — поворот вокруг кости как в T-позе
        G0 = frame_of(np.broadcast_to(rest_dir[name], (F, 3)), np.broadcast_to(rests[0], (F, 3)))
        h = np.where(np.isfinite(h), h, G0[..., 0])
        hr = np.where(np.isfinite(hr), hr, np.array(rests[0], float))
    Fcur = frame_of(d, h)
    Frest = frame_of(np.broadcast_to(rest_dir[name], d.shape), hr)
    G = Fcur @ np.swapaxes(Frest, 1, 2)             # поворот от T-позы к кадру (в осях скелета)
    world[name] = G @ rest_local[name]

act = bpy.data.actions.new(NAME + "_take")
arm.animation_data_create()
arm.animation_data.action = act
quats = {}
for name, parent, a, b, hint, rh_ in BONES:
    W = world[name]
    if parent is None:
        L = np.linalg.inv(rest_local[name]) @ W
    else:
        L = np.linalg.inv(rest_local[name]) @ rest_local[parent] @ np.linalg.inv(world[parent]) @ W
    q = np.array([Matrix(m.tolist()).to_quaternion()[:] for m in L])
    for i in range(1, F):                            # без перескоков знака — иначе Unity крутит кость на 360°
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    quats[name] = q

# челюсть: угол по открытию рта относительно «закрытого» (5% самых закрытых кадров), сглажено
m = mouth.copy()
okm = np.isfinite(m)
if okm.mean() > 0.3:
    idx = np.arange(F)
    m = np.interp(idx, idx[okm], m[okm])
    k = max(1, int(round(FPS / 10)))
    m = np.convolve(np.pad(m, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    ang = np.clip((m - np.percentile(m, 5)) / 0.075, 0, 0.45)  # рот 1 см ≈ 7.6°, не больше ~26°
else:
    ang = np.zeros(F)
quats["Jaw"] = np.stack([np.cos(ang / 2), np.sin(ang / 2), np.zeros(F), np.zeros(F)], -1)
print("JAW_DEG max", round(float(np.degrees(ang.max())), 1), "median", round(float(np.degrees(np.median(ang))), 1))

pb_hips = arm.pose.bones["Hips"]
loc_world = hold(hipc) - np.array(heads["Hips"])
loc_local = loc_world @ np.linalg.inv(rest_local["Hips"]).T


def channelbag():
    try:
        from bpy_extras import anim_utils
        slot = act.slots.new(id_type="OBJECT", name=NAME)
        arm.animation_data.action_slot = slot
        return anim_utils.action_ensure_channelbag_for_slot(act, slot)
    except Exception:
        return act


bag = channelbag()


def write_curve(path, index, values, group):
    fc = bag.fcurves.new(path, index=index)
    fc.keyframe_points.add(F)
    co = np.empty(F * 2)
    co[0::2] = np.arange(F)
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [1] * F)  # LINEAR
    fc.update()


for name, q in quats.items():
    pbn = f'pose.bones["{name}"]'
    arm.pose.bones[name].rotation_mode = "QUATERNION"
    for k in range(4):
        write_curve(pbn + ".rotation_quaternion", k, q[:, k], name)
for k in range(3):
    write_curve('pose.bones["Hips"].location', k, loc_local[:, k], "Hips")

# проверка: насколько поставленный скелет совпадает с точками
check, per = [], {}
for f in np.linspace(0, F - 1, min(F, 24)).astype(int):
    scene.frame_set(int(f))
    bpy.context.view_layer.update()
    for bone, key in (("LeftForeArm", "LeftForeArm"), ("RightForeArm", "RightForeArm"), ("LeftHand", "LeftHand"),
                      ("RightHand", "RightHand"), ("LeftLeg", "LeftLeg"), ("RightLeg", "RightLeg"),
                      ("LeftFoot", "LeftFoot"), ("RightFoot", "RightFoot"), ("Head", "head"),
                      ("LeftToeBase", "Left_ball"), ("RightToeBase", "Right_ball"), ("Spine1", "spine1"), ("Neck", "neck")):
        got = np.array(arm.matrix_world @ arm.pose.bones[bone].head)
        want = P[key][f]
        if np.isfinite(want).all():
            e = float(np.linalg.norm(got - want))
            check.append(e)
            per.setdefault(bone, []).append((e, int(f)))
print("SKELETON_FIT_CM", round(float(np.median(check) * 100), 1), round(float(np.max(check) * 100), 1))
for bone, v in per.items():
    e = np.array([x for x, _ in v])
    print("  FIT", bone, round(float(np.median(e) * 100), 1), round(float(e.max() * 100), 1), "кадр", v[int(e.argmax())][1])

os.makedirs(os.path.dirname(OUT_FBX), exist_ok=True)
np.savez(os.path.splitext(OUT_FBX)[0] + "_points.npz", **{k: v for k, v in P.items() if np.ndim(v) == 2})  # для сверки
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.ops.export_scene.fbx(filepath=OUT_FBX, use_selection=True, object_types={"ARMATURE"}, add_leaf_bones=False,
                         bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                         bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0,
                         apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL",
                         axis_forward="-Z", axis_up="Y", primary_bone_axis="Y", secondary_bone_axis="X",
                         armature_nodetype="NULL")
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=os.path.splitext(OUT_FBX)[0] + ".blend")
print("HUMANOID_FBX", OUT_FBX, "frames", F)
