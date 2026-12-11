"""
Пробная голова с 52 выражениями (face_test/download/facecap.glb): FBX для Unity и запечённая сетка для окна просмотра.
blender -b --factory-startup -P face_head_blender.py -- <facecap.glb> <out.fbx> <out.npz>
Голова ставится макушкой вверх (Z), лицом к +Y (в Unity — лицом вперёд, +Z), размером с настоящую (~0.24 м), низ шеи — в начале координат.
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, out_fbx, out_npz = argv
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
dg = bpy.context.evaluated_depsgraph_get()
allv = np.concatenate([np.array([list(o.matrix_world @ v.co) for v in o.data.vertices]) for o in meshes])
lo, hi = allv.min(0), allv.max(0)
size = float((hi - lo)[2])
scale = 0.24 / max(size, 1e-6)
# корень: пустышка FaceHead; меши — под ним, все преобразования применены
root = bpy.data.objects.new("FaceHead", None)
bpy.context.scene.collection.objects.link(root)
for o in meshes:
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in list(bpy.context.scene.objects):
    if o.type == "EMPTY" and o is not root:
        bpy.data.objects.remove(o, do_unlink=True)
cx, cy = (lo + hi)[0] / 2, (lo + hi)[1] / 2
for o in meshes:
    for v in o.data.vertices:
        v.co.x = -(v.co.x - cx) * scale          # разворот на 180° вокруг вертикали: лицом к +Y
        v.co.y = -(v.co.y - cy) * scale
        v.co.z = (v.co.z - lo[2]) * scale
    if o.data.shape_keys:
        for kb in o.data.shape_keys.key_blocks:
            for d in kb.data:
                d.co.x = -(d.co.x - cx) * scale
                d.co.y = -(d.co.y - cy) * scale
                d.co.z = (d.co.z - lo[2]) * scale
    o.parent = root
# сетка для просмотра: вершины, треугольники, сдвиги 52 выражений
V, F, C, D, names, off = [], [], [], {}, [], 0
for o in meshes:
    me = o.data
    me.calc_loop_triangles()
    n = len(me.vertices)
    base = np.array([list(v.co) for v in me.vertices])
    V.append(base)
    F.append(np.array([list(t.vertices) for t in me.loop_triangles]) + off)
    col = [0.85, 0.72, 0.62] if me.shape_keys else [0.95, 0.95, 0.95]
    C.append(np.tile(col, (n, 1)))
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks[1:]:
            d = np.zeros((0, 3))
            D.setdefault(kb.name, []).append((off, np.array([list(x.co) for x in kb.data]) - base))
    off += n
Vall = np.concatenate(V)
keys = sorted(D)
deltas = np.zeros((len(keys), len(Vall), 3), np.float32)
for k, name in enumerate(keys):
    for o0, d in D[name]:
        deltas[k, o0:o0 + len(d)] = d
np.savez_compressed(out_npz, verts=Vall.astype(np.float32), faces=np.concatenate(F).astype(np.int32),
                    vcol=np.concatenate(C).astype(np.float32), names=np.array(keys), deltas=deltas)
# глаза — отдельные объекты с центром вращения в середине глазного яблока: LeftEye / RightEye (как кости глаз)
plain = [o for o in meshes if not o.data.shape_keys]
pairs = [(a, b) for i, a in enumerate(plain) for b in plain[i + 1:] if len(a.data.vertices) == len(b.data.vertices)]
if pairs:
    from mathutils import Vector
    for o in pairs[0]:
        c = sum((v.co for v in o.data.vertices), Vector()) / len(o.data.vertices)
        for v in o.data.vertices:
            v.co -= c
        o.location = c
        o.name = "LeftEye" if c.x < 0 else "RightEye"     # лицом к +Y: левый глаз героя — на -X
    print("FACE_HEAD eyes", [o.name for o in pairs[0]])
bpy.ops.export_scene.fbx(filepath=out_fbx, use_selection=False, object_types={"EMPTY", "MESH"},
                         axis_forward="-Z", axis_up="Y", add_leaf_bones=False, bake_anim=False,
                         use_mesh_modifiers=True, mesh_smooth_type="FACE")
print(f"FACE_HEAD size_was={size:.3f} keys={len(keys)} verts={len(Vall)}")
