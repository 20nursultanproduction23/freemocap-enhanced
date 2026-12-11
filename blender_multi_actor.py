"""
Все актёры записи — в одну сцену Blender.

Для каждой папки multi_actor/actor_i запускает дополнение FreeMoCap для Blender (ajc27) — оно строит
скелет, кости и выгружает actor_i/3d_models/actor_i.fbx и .bvh. Потом сводит всех в одну сцену
<запись>/multi_actor/all_actors.blend.

    python blender_multi_actor.py <папка_записи> [--blender путь\\к\\blender.exe]

Blender запускается в фоне (окна не будет), открытый у вас Blender не трогается.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

STEAM = [r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
         r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe"]

RUN_ADDON = r'''
import sys, traceback
argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[2])
try:
    from ajc27_freemocap_blender_addon.main import ajc27_run_as_main_function
    ajc27_run_as_main_function(recording_path=argv[0], blend_file_path=argv[1])
except Exception:
    traceback.print_exc()
    sys.exit(1)
'''

MERGE = r'''
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
out, blends = argv[0], argv[1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
end = 0
for path in blends:
    name = path.replace("\\", "/").split("/")[-1][:-6]
    col = bpy.data.collections.new(name)
    sc.collection.children.link(col)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n not in ("Camera", "Light")]
        dst.scenes = list(src.scenes)
    for o in dst.objects:
        if o is not None and o.type not in ("CAMERA", "LIGHT"):
            col.objects.link(o)
    for s in dst.scenes:
        end = max(end, s.frame_end)
        sc.render.fps = s.render.fps
        bpy.data.scenes.remove(s)
sc.frame_start, sc.frame_end = 0, end
light = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sc.collection.objects.link(light)
bpy.ops.wm.save_as_mainfile(filepath=out)
print("MERGED", out, "frames", end)
'''


SCENE = r'''
import bpy, sys, os
argv = sys.argv[sys.argv.index("--") + 1:]
out, fps, sound, blends = argv[0], float(argv[1]), argv[2], argv[3:]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = int(round(fps))
end = 0
for path in blends:
    name = os.path.basename(path)[:-6]
    col = bpy.data.collections.new(name)
    sc.collection.children.link(col)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = list(src.objects)
        dst.scenes = list(src.scenes)
    for o in dst.objects:
        if o is not None:
            col.objects.link(o)
    for s in dst.scenes:
        end = max(end, s.frame_end)
        bpy.data.scenes.remove(s)
sc.frame_start, sc.frame_end = 0, end
if sound != "-" and os.path.isfile(sound):
    sc.sequence_editor_create()
    seq = sc.sequence_editor
    strips = getattr(seq, "strips", None) or seq.sequences
    strips.new_sound("take_audio", sound, 1, 0)
    sc.use_audio_scrub = True
light = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sc.collection.objects.link(light)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out)
print("SCENE", out, "frames", end)
'''


def find_blender(user_path):
    if user_path:
        return user_path
    try:
        from freemocap.core_processes.export_data.blender_stuff.get_best_guess_of_blender_path import \
            get_best_guess_of_blender_path
        p = get_best_guess_of_blender_path()
        if p:
            return p
    except Exception:
        pass
    for p in STEAM:
        if os.path.isfile(p):
            return p
    sys.exit("Не нашёл blender.exe — укажите --blender путь")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--blender", default=None)
    ap.add_argument("--unity-only", action="store_true", help="только FBX-гуманоиды для Unity (быстро)")
    a = ap.parse_args()
    blender = find_blender(a.blender)
    multi = os.path.join(a.recording, "multi_actor")
    actors = sorted(d for d in glob.glob(os.path.join(multi, "actor_*")) if os.path.isdir(d))
    if not actors:
        sys.exit(f"Нет папок актёров в {multi} — сначала обработка (mocap_multi.py)")
    toml = glob.glob(os.path.join(a.recording, "*calibration*.toml"))
    fps = 30.0
    try:
        import json
        fps = float(json.load(open(os.path.join(multi, "report.json"), encoding="utf-8")).get("fps") or 30.0)
    except Exception:
        pass

    # FBX-гуманоид для Unity: кости как у Mixamo, анимация сразу надевается на любого Humanoid-персонажа
    for old in glob.glob(os.path.join(multi, "unity", "actor_*_humanoid*")):
        os.remove(old)  # от прошлой выгрузки (актёров могло стать меньше)
    sf = os.path.join(multi, "scene_frame.json")
    if os.path.isfile(sf):
        os.remove(sf)  # актёры могли пересчитаться — общая сцена считается заново
    unity_dir = os.path.join(multi, "unity")
    os.makedirs(unity_dir, exist_ok=True)
    total = len(actors) * (1 if a.unity_only else 2) + (1 if a.unity_only else 2)
    step = 0
    hum_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unity_humanoid_blender.py")
    import numpy as np
    good = []
    for d in actors:
        bp = os.path.join(d, "output_data", "mediapipe_body_3d_xyz.npy")
        if os.path.isfile(bp) and np.isfinite(np.load(bp)[:, [11, 12, 23, 24], 0]).all(1).sum() >= 2:
            good.append(d)
        else:
            print(f"    {os.path.basename(d)}: в 3D почти не собрался — пропускаю", flush=True)
    actors = good
    if not actors:
        sys.exit("Нет актёров с собранным 3D")
    total = len(actors) * (1 if a.unity_only else 2) + (1 if a.unity_only else 2)
    for d in actors:
        step += 1
        name = os.path.basename(d)
        out_fbx = os.path.join(unity_dir, name + "_humanoid.fbx")
        print(f"[{step}/{total}] {name}: скелет для Unity (Humanoid)...", flush=True)
        r = subprocess.run([blender, "-b", "--factory-startup", "-P", hum_py, "--", d, out_fbx, str(fps)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        fit = [l for l in r.stdout.splitlines() if l.startswith("SKELETON_FIT_CM")]
        if r.returncode != 0 or not os.path.isfile(out_fbx):
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit(f"Не получилось выгрузить {name} для Unity")
        if fit:
            med = fit[0].split()[1]
            print(f"    готово: {out_fbx} (скелет совпадает с точками в среднем до {med} см)", flush=True)
    import shutil
    # инструменты для Unity (папку MocapTools положить в Assets один раз): авто-импорт и сборка кат-сцены
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unity", "MocapTools")
    old = os.path.join(unity_dir, "MocapImporter.cs")
    if os.path.isfile(old):
        os.remove(old)
    if os.path.isdir(tools):
        shutil.copytree(tools, os.path.join(unity_dir, "MocapTools"), dirs_exist_ok=True)
    try:
        import clips as _clips
        if _clips.export_json(os.path.dirname(unity_dir)):
            print("    нарезка для игры: unity/clips.json", flush=True)
    except Exception as e:
        print(f"    нарезка не записана: {e}", flush=True)

    # предметы по меткам и звук дубля — в ту же общую сцену
    step += 1
    print(f"[{step}/{total}] предметы, звук и общая сцена...", flush=True)
    props_fbx = os.path.join(unity_dir, "props.fbx")
    for old in (props_fbx, os.path.join(unity_dir, "props.blend")):
        if os.path.isfile(old):
            os.remove(old)
    if glob.glob(os.path.join(multi, "props", "prop_*.npz")):
        r = subprocess.run([blender, "-b", "--factory-startup", "-P",
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), "unity_props_blender.py"),
                            "--", multi, props_fbx, str(fps)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = [l for l in r.stdout.splitlines() if l.startswith("PROPS_FBX")]
        if os.path.isfile(props_fbx):
            print(f"    предметы: {props_fbx} {line[0].split(' ', 2)[2] if line else ''}", flush=True)
        else:
            print(r.stdout[-2000:], r.stderr[-2000:])
            print("    предметы не выгрузились", flush=True)
    sound = "-"
    try:
        import take_audio
        info = take_audio.attach(os.path.abspath(a.recording))
        if info.get("ok"):
            sound = info["out"]
            print(f"    звук: {os.path.basename(sound)} ({info['method']}, сдвиг {info['offset_s']:+.3f} с)", flush=True)
        else:
            print(f"    звук: {info.get('why')}", flush=True)
    except Exception as e:
        print(f"    звук не подключён: {e}", flush=True)
    try:   # когда актёры в кадре (вход/выход) -> в кат-сцене герой выключен вне этого
        _rp = os.path.join(os.path.dirname(unity_dir), "report.json")
        _rep = json.load(open(_rp, encoding="utf-8"))
        if _rep.get("present"):
            with open(os.path.join(unity_dir, "presence.json"), "w", encoding="utf-8") as fh:
                json.dump({"fps": _rep.get("fps", 30), "actors": [{"runs": [t for r in a for t in r]} for a in _rep["present"]]}, fh)
    except Exception as e:
        print(f"    presence.json не записан: {e}", flush=True)
    try:
        import face as _face
        fl = _face.export_unity(os.path.dirname(unity_dir), unity_dir)
        if fl:
            print(f"    лицо: " + ", ".join(os.path.basename(x) for x in fl), flush=True)
    except Exception as e:
        print(f"    лицо не выгружено: {e}", flush=True)
    try:
        import shots as _shots
        sp = _shots.make(os.path.dirname(unity_dir))
        if sp:
            n = len(json.load(open(sp, encoding="utf-8"))["shots"])
            print(f"    планы камеры: {n} (unity/shots.json), удары: unity/hits.json", flush=True)
    except Exception as e:
        print(f"    планы камеры не составлены: {e}", flush=True)
    scene_py = os.path.join(tempfile.gettempdir(), "fmc_unity_scene.py")
    open(scene_py, "w", encoding="utf-8").write(SCENE)
    parts = [os.path.join(unity_dir, os.path.basename(d) + "_humanoid.blend") for d in actors]
    parts += [p for p in [os.path.join(unity_dir, "props.blend")] if os.path.isfile(p)]
    scene_out = os.path.join(unity_dir, "scene.blend")
    r = subprocess.run([blender, "-b", "--factory-startup", "-P", scene_py, "--", scene_out, str(fps), sound] + parts,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "SCENE" in r.stdout:
        print(f"    общая сцена для проверки в Blender: {scene_out}", flush=True)
    else:
        print(r.stdout[-2000:], r.stderr[-2000:])
    if a.unity_only:
        print(f"ГОТОВО {unity_dir}")
        return

    # Дополнение лежит в site-packages рядом с numpy этой среды; Blender со своим Python не должен его видеть,
    # поэтому кладём копию дополнения в отдельную папку.
    import ajc27_freemocap_blender_addon as addon
    work = tempfile.mkdtemp(prefix="fmc_blender_")
    shutil.copytree(os.path.dirname(addon.__file__), os.path.join(work, "ajc27_freemocap_blender_addon"))
    run_py, merge_py = os.path.join(work, "run_addon.py"), os.path.join(work, "merge.py")
    open(run_py, "w", encoding="utf-8").write(RUN_ADDON)
    open(merge_py, "w", encoding="utf-8").write(MERGE)

    blends = []
    for i, d in enumerate(actors):
        name = os.path.basename(d)
        if toml and not glob.glob(os.path.join(d, "*calibration*.toml")):
            shutil.copy(toml[0], d)
        blend = os.path.join(d, name + ".blend")
        step += 1
        print(f"[{step}/{total}] {name}: строю скелет в Blender...", flush=True)
        r = subprocess.run([blender, "-b", "--factory-startup", "-P", run_py, "--", d, blend, work],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or not os.path.isfile(blend):
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit(f"Blender не собрал {name}")
        print(f"    готово: {blend}, модели в {os.path.join(d, '3d_models')}", flush=True)
        blends.append(blend)

    out = os.path.join(multi, "all_actors.blend")
    print(f"[{total}/{total}] свожу всех в одну сцену...", flush=True)
    r = subprocess.run([blender, "-b", "--factory-startup", "-P", merge_py, "--", out] + blends,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "MERGED" not in r.stdout:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit("Не получилось свести сцену")
    shutil.rmtree(work, ignore_errors=True)
    print(f"ГОТОВО {out}")


if __name__ == "__main__":
    main()
