"""
Запекает модель героя (FBX) для окна просмотра: упрощённая сетка, веса костей, кости в позе покоя.
blender -b --factory-startup -P hero_bake_blender.py -- <hero.fbx> <out.npz> [треугольников]
Всё в метрах, ось Z вверх (как в общей сцене мокапа).
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
target = int(argv[2]) if len(argv) > 2 else 6000
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=False)
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and
          (o.find_armature() == arm or o.parent == arm)]
# поза покоя
arm.data.pose_position = "REST"
bpy.context.view_layer.update()
bones = list(arm.data.bones)
names = [b.name for b in bones]
bidx = {n: i for i, n in enumerate(names)}
parents = np.array([bidx[b.parent.name] if b.parent else -1 for b in bones])
Mw = arm.matrix_world
head = np.array([list(Mw @ b.head_local) for b in bones])
tail = np.array([list(Mw @ b.tail_local) for b in bones])
total = sum(len(m.data.polygons) for m in meshes)
ratio = min(1.0, target / max(1, total * 2))
V, Fc, W, C = [], [], [], []
off = 0
for m in meshes:
    if ratio < 1.0:
        dec = m.modifiers.new("dec", "DECIMATE")
        dec.ratio = ratio
        # снять арматуру с расчёта: решимация в покое
    dg = bpy.context.evaluated_depsgraph_get()
    for mod in m.modifiers:
        if mod.type == "ARMATURE":
            mod.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get()
    me_eval = m.evaluated_get(dg)
    me = me_eval.to_mesh()
    me.calc_loop_triangles()
    mw = m.matrix_world
    vg = {g.index: g.name for g in m.vertex_groups}
    col = None
    if m.active_material is not None:
        try:
            bsdf = m.active_material.node_tree.nodes.get("Principled BSDF")
            col = list(bsdf.inputs["Base Color"].default_value)[:3] if bsdf else list(m.active_material.diffuse_color)[:3]
        except Exception:
            col = list(m.active_material.diffuse_color)[:3]
    for v in me.vertices:
        V.append(list(mw @ v.co))
        ws = sorted(((g.weight, vg.get(g.group)) for g in v.groups if vg.get(g.group) in bidx), reverse=True)[:4]
        s = sum(w for w, _ in ws) or 1.0
        row = [(bidx[n], w / s) for w, n in ws] + [(0, 0.0)] * (4 - len(ws))
        if not ws:
            row[0] = (0, 1.0)
        W.append(row)
        C.append(col or [0.7, 0.7, 0.7])
    for t in me.loop_triangles:
        Fc.append([off + i for i in t.vertices])
    off += len(me.vertices)
    me_eval.to_mesh_clear()
W = np.array(W)
np.savez_compressed(out, verts=np.array(V, np.float32), faces=np.array(Fc, np.int32),
                    widx=W[:, :, 0].astype(np.int16), wval=W[:, :, 1].astype(np.float32),
                    vcol=np.array(C, np.float32), names=np.array(names), parents=parents,
                    head=head.astype(np.float32), tail=tail.astype(np.float32))
print(f"HERO_BAKED verts={len(V)} faces={len(Fc)} bones={len(names)}")
