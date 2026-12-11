"""
Запускается ВНУТРИ Blender: blender -b -P unity_props_blender.py -- <multi_actor> <выход.fbx> <fps>

Каждый предмет (multi_actor/props/prop_<n>.npz) — пустышка «Prop_<n>» с ключами на каждом кадре, в той же
общей сцене, что и скелеты актёров (scene_frame.py). В Unity: положите модель меча дочерней к Prop_<n>
(или используйте MocapProp.cs) — он полетит ровно как в съёмке. Оси пустышки = оси бумажной метки:
X вправо по метке, Y вверх по метке, Z из метки.
"""
import glob
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
MULTI, OUT_FBX, FPS = argv[0], argv[1], float(argv[2])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_frame  # noqa: E402

W = scene_frame.load(MULTI, FPS)
R_w = np.asarray(W["R"])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = int(round(FPS))
end = 0
made = []
# общий корень «Props» в нуле сцены: иначе Unity делает единственный предмет корнем файла и теряет его имя
root = bpy.data.objects.new("Props", None)
sc.collection.objects.link(root)
for p in sorted(glob.glob(os.path.join(MULTI, "props", "prop_*.npz"))):
    z = np.load(p)
    pos = scene_frame.apply(W, z["pos"])
    rot = np.einsum("ij,fjk->fik", R_w, z["rot"])
    name = "Prop_" + os.path.basename(p)[5:-4]
    o = bpy.data.objects.new(name, None)
    o.empty_display_type = "ARROWS"
    o.empty_display_size = 0.15
    sc.collection.objects.link(o)
    o.parent = root
    o.rotation_mode = "QUATERNION"
    F = len(pos)
    end = max(end, F - 1)
    prev = None
    for f in range(F):
        if not (np.isfinite(pos[f]).all() and np.isfinite(rot[f]).all()):
            continue
        m = Matrix([[*rot[f][0], pos[f][0]], [*rot[f][1], pos[f][1]], [*rot[f][2], pos[f][2]], [0, 0, 0, 1]])
        loc, q, _ = m.decompose()
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        prev = q
        o.location, o.rotation_quaternion = loc, q
        o.keyframe_insert("location", frame=f)
        o.keyframe_insert("rotation_quaternion", frame=f)
    made.append(name)
sc.frame_start, sc.frame_end = 0, end
if made:
    for o in sc.objects:
        o.select_set(True)
    bpy.ops.export_scene.fbx(filepath=OUT_FBX, use_selection=True, object_types={"EMPTY"},
                             bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0,
                             apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL",
                             axis_forward="-Z", axis_up="Y")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.splitext(OUT_FBX)[0] + ".blend")
print("PROPS_FBX", OUT_FBX if made else "-", made)
